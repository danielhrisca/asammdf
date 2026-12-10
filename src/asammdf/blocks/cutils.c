#define NPY_NO_DEPRECATED_API NPY_2_2_API_VERSION
#define PY_SSIZE_T_CLEAN 1
#include <Python.h>
#define _FILE_OFFSET_BITS 64
#include "numpy/arrayobject.h"
#include "numpy/ndarrayobject.h"
#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>
#include <time.h>
#include <libdeflate.h>
#include <lz4.h>
#include <lz4frame.h>
#include <zstd.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#include <process.h>
#define FSEEK64(file, address, whence) _fseeki64((file), (address), (whence))
#define FTELL64(file) _ftelli64(file)
#else
#include <pthread.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#define Sleep(x) usleep((int)(1000 * (x)))
#define FSEEK64(file, address, whence) fseeko((file), (address), (whence))
#define FTELL64(file) ftello(file)
#endif

#define MAX(a,b) ((a) > (b) ? (a) : (b))
#define MIN(a,b) ((a) < (b) ? (a) : (b))

#if defined(_WIN32)
  /* Windows thread entry functions must return DWORD (0 on success) */
  #define THREAD_RETURN_NULL() return (DWORD)0
#else
  /* POSIX thread entry functions return void*, NULL on success */
  #define THREAD_RETURN_NULL() return (void *)NULL
#endif

#define PY_PRINTF(o)              \
    PyObject_Print(o, stdout, 0); \
    printf("\n");

char err_string[1024];

struct sort_group
{
  uint64_t id;
  uint64_t size;
  PyObject *mlist;
  Py_ssize_t total;
  PyObject *out;
  unsigned char *ptr;
};

static int compare_sort_group(const void *a, const void *b)
{
  uint64_t x = ((const struct sort_group *)a)->id, y = ((const struct sort_group *)b)->id;
  return (x > y) - (x < y);
}

// binary search, the groups are sorted by record ID
static inline Py_ssize_t find_sort_group(const struct sort_group *groups, Py_ssize_t n_groups, uint64_t rec_id)
{
  Py_ssize_t lo = 0, hi = n_groups;
  while (lo < hi) {
    Py_ssize_t mid = lo + (hi - lo) / 2;
    if (groups[mid].id < rec_id)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < n_groups && groups[lo].id == rec_id ? lo : -1;
}


static PyObject *sort_data_block(PyObject *self, PyObject *args)
{
  uint64_t id_size = 0, position = 0, size, rec_id, length;
  uint64_t rec_size;
  PyObject *signal_data, *partial_records, *record_size, *optional = NULL;
  PyObject *key, *value, *rem = NULL;
  unsigned char *buf, *orig;
  struct sort_group *groups = NULL;
  Py_ssize_t n_groups = 0;
  int bad = 0;

  if (!PyArg_ParseTuple(args, "OOOK|O", &signal_data, &partial_records, &record_size, &id_size, &optional))
    return NULL;

  n_groups = PyDict_Size(record_size);
  if (n_groups < 0)
    return NULL;

  if (n_groups > 0) {
    groups = (struct sort_group *)calloc((size_t)n_groups, sizeof(*groups));
    if (!groups)
      return PyErr_NoMemory();

    Py_ssize_t pos = 0, idx = 0;
    while (PyDict_Next(record_size, &pos, &key, &value)) {
      groups[idx].id = PyLong_AsUnsignedLongLong(key);
      groups[idx].size = PyLong_AsUnsignedLongLong(value);
      if (PyErr_Occurred())
        goto cleanup;
      groups[idx].mlist = PyDict_GetItem(partial_records, key);
      idx++;
    }
    qsort(groups, (size_t)n_groups, sizeof(*groups), compare_sort_group);
  }

  orig = (unsigned char *)PyBytes_AsString(signal_data);
  if (!orig)
    goto cleanup;
  size = (uint64_t)PyBytes_Size(signal_data);
  buf = orig;

  // Pass 1: find the byte count needed per record ID
  while (position + id_size < size) {
    rec_id = 0;
    for (unsigned char i = 0; i < id_size; i++, buf++)
      rec_id |= ((uint64_t)(*buf)) << (i << 3);

    Py_ssize_t g = find_sort_group(groups, n_groups, rec_id);
    if (g < 0 || !groups[g].mlist) {
      bad = 1;
      break;
    }

    rec_size = groups[g].size;
    if (rec_size) {
      if (rec_size > size - position - id_size)
        break;
      groups[g].total += rec_size;
      buf += rec_size;
    }
    else {
      if (4 > size - position - id_size)
        break;
      rec_size = ((uint32_t)buf[3] << 24) | ((uint32_t)buf[2] << 16) | ((uint32_t)buf[1] << 8) | buf[0];
      length = rec_size + 4;
      if (length > size - position - id_size)
        break;
      groups[g].total += (Py_ssize_t)length;
      buf += length;
    }

    position = (uint64_t)(buf - orig);
  }

  for (Py_ssize_t g = 0; g < n_groups; g++) {
    if (groups[g].total > 0) {
      groups[g].out = PyBytes_FromStringAndSize(NULL, groups[g].total);
      if (!groups[g].out)
        goto cleanup;
      groups[g].ptr = (unsigned char *)PyBytes_AsString(groups[g].out);
    }
  }

  // Pass 2: copy records into one contiguous bytes object per record ID
  buf = orig;
  unsigned char *stop = orig + position;
  while (buf < stop) {
    rec_id = 0;
    for (unsigned char i = 0; i < id_size; i++, buf++)
      rec_id |= ((uint64_t)(*buf)) << (i << 3);

    Py_ssize_t g = find_sort_group(groups, n_groups, rec_id);
    rec_size = groups[g].size;
    if (rec_size) {
      memcpy(groups[g].ptr, buf, rec_size);
      groups[g].ptr += rec_size;
      buf += rec_size;
    }
    else {
      rec_size = ((uint32_t)buf[3] << 24) | ((uint32_t)buf[2] << 16) | ((uint32_t)buf[1] << 8) | buf[0];
      length = rec_size + 4;
      memcpy(groups[g].ptr, buf, (size_t)length);
      groups[g].ptr += length;
      buf += length;
    }
  }

  for (Py_ssize_t g = 0; g < n_groups; g++) {
    if (groups[g].out) {
      if (PyList_Append(groups[g].mlist, groups[g].out) < 0)
        goto cleanup;
      Py_CLEAR(groups[g].out);
    }
  }

  if (bad)
    rem = PyBytes_FromStringAndSize(NULL, 0);
  else
    rem = PyBytes_FromStringAndSize((const char *)(orig + position), (Py_ssize_t)(size - position));

cleanup:
  if (groups) {
    for (Py_ssize_t g = 0; g < n_groups; g++)
      Py_XDECREF(groups[g].out);
    free(groups);
  }
  return rem;
}

static Py_ssize_t calc_size(char *buf)
{
  /* the VLSD length is an unsigned 32 bit integer, Py_ssize_t is 64 bit on all built platforms */
  return (Py_ssize_t)((uint32_t)(unsigned char)buf[3] << 24 |
                      (uint32_t)(unsigned char)buf[2] << 16 |
                      (uint32_t)(unsigned char)buf[1] << 8 |
                      (uint32_t)(unsigned char)buf[0]);
}

static PyObject *extract(PyObject *self, PyObject *args)
{
  Py_ssize_t i = 0, count, max = 0, list_count;
  int64_t offset;
  Py_ssize_t pos = 0, size = 0;
  PyObject *signal_data, *is_byte_array, *offsets, *offsets_list = NULL;
  char *buf;
  PyArrayObject *vals;
  PyArray_Descr *descr_init, *descr;
  unsigned char *addr2;

  if (!PyArg_ParseTuple(args, "OOO", &signal_data, &is_byte_array, &offsets))
  {
    return NULL;
  }
  else
  {
    Py_ssize_t max_size = 0;
    Py_ssize_t retval = PyBytes_AsStringAndSize(signal_data, &buf, &max_size);

    if (retval == -1)
    {
      printf("PyBytes_AsStringAndSize error\n");
      return NULL;
    }

    count = 0;
    pos = 0;

    if (offsets == Py_None)
    {
      while ((pos + 4) <= max_size)
      {
        size = calc_size(&buf[pos]);

        if ((pos + 4 + size) > max_size)
          break;

        if (max < size)
          max = size;
        pos += 4 + size;
        count++;
      }
    }
    else
    {
      offsets_list = PyObject_CallMethod(offsets, "tolist", NULL);
      list_count = (Py_ssize_t)PyList_Size(offsets_list);
      for (i = 0; i < list_count; i++)
      {
        offset = (int64_t)PyLong_AsLongLong(PyList_GetItem(offsets_list, i));
        // offsets of 2**63 and more give -1 with an OverflowError, the samples end at the first bad offset
        if ((offset < 0) || (offset > max_size - 4)) {
          PyErr_Clear();
           break;
        }
        size = calc_size(&buf[offset]);
        if ((offset + 4 + size) > max_size)
          break;
        if (max < size)
          max = size;
        count++;
      }
    }

    if (PyObject_IsTrue(is_byte_array))
    {

      npy_intp dims[2];
      dims[0] = count;
      dims[1] = max;

      vals = (PyArrayObject *)PyArray_ZEROS(2, dims, NPY_UBYTE, 0);

      if (offsets == Py_None)
      {
        pos = 0;
        for (i = 0; i < count; i++)
        {
          addr2 = (unsigned char *)PyArray_GETPTR2(vals, i, 0);
          size = calc_size(&buf[pos]);
          pos += 4;
          memcpy(addr2, &buf[pos], size);
          pos += size;
        }
      }
      else
      {
        for (i = 0; i < count; i++)
        {
          addr2 = (unsigned char *)PyArray_GETPTR2(vals, i, 0);
          offset = (int64_t)PyLong_AsLongLong(PyList_GetItem(offsets_list, i));
          size = calc_size(&buf[offset]);
          memcpy(addr2, &buf[offset + 4], size);
        }
      }
    }
    else
    {
      npy_intp dims[1];
      dims[0] = count;

      descr_init = PyArray_DescrFromType(NPY_STRING);
      descr = PyArray_DescrNew(descr_init);
      Py_XDECREF((PyObject *) descr_init);
      PyDataType_SET_ELSIZE(descr, max);

      vals = (PyArrayObject *)PyArray_Zeros(1, dims, descr, 0);

      if (offsets == Py_None)
      {

        pos = 0;
        for (i = 0; i < count; i++)
        {
          addr2 = (unsigned char *)PyArray_GETPTR1(vals, i);
          size = calc_size(&buf[pos]);
          pos += 4;
          memcpy(addr2, &buf[pos], size);
          pos += size;
        }
      }
      else
      {
        for (i = 0; i < count; i++)
        {
          addr2 = (unsigned char *)PyArray_GETPTR1(vals, i);
          offset = (int64_t)PyLong_AsLongLong(PyList_GetItem(offsets_list, i));
          size = calc_size(&buf[offset]);
          memcpy(addr2, &buf[offset + 4], size);
        }
      }
    }
    if (offsets_list) Py_XDECREF(offsets_list);
  }

  return (PyObject *)vals;
}

static PyObject *lengths(PyObject *self, PyObject *args)
{
  Py_ssize_t i = 0;
  Py_ssize_t count;
  PyObject *lst, *values, *item;

  if (!PyArg_ParseTuple(args, "O", &lst))
  {
    return NULL;
  }
  else
  {

    count = PyList_Size(lst);

    values = PyTuple_New(count);

    for (i = 0; i < (Py_ssize_t)count; i++)
    {
      item = PyList_GetItem(lst, i);
      PyTuple_SetItem(values, i, PyLong_FromSsize_t(PyBytes_Size(item)));
    }
  }

  return values;
}

static PyObject *get_vlsd_offsets(PyObject *self, PyObject *args)
{
  Py_ssize_t i = 0;
  Py_ssize_t count;
  PyObject *lst, *item, *result;
  npy_intp dim[1];
  PyArrayObject *values;

  uint64_t current_size = 0;

  void *h_result;

  if (!PyArg_ParseTuple(args, "O", &lst))
  {
    return NULL;
  }
  else
  {

    count = PyList_Size(lst);
    dim[0] = (Py_ssize_t)count;
    values = (PyArrayObject *)PyArray_SimpleNew(1, dim, NPY_ULONGLONG);

    for (i = 0; i < (Py_ssize_t)count; i++)
    {
      h_result = PyArray_GETPTR1(values, i);
      item = PyList_GetItem(lst, i);
      *((uint64_t *)h_result) = current_size;
      current_size += (uint64_t)PyBytes_Size(item);
    }
  }

  result = PyTuple_Pack(2, values, PyLong_FromUnsignedLongLong(current_size));

  return result;
}

static PyObject *get_vlsd_max_sample_size(PyObject *self, PyObject *args)
{
  Py_ssize_t i = 0;
  Py_ssize_t count = 0;
  PyObject *data, *offsets;
  uint64_t max_size = 0;
  uint32_t vlsd_size = 0;
  char *inptr = NULL, *data_end = NULL, *current_position = NULL;

  uint64_t current_size = 0, *offsets_array;

  if (!PyArg_ParseTuple(args, "OOn", &data, &offsets, &count))
  {
    return NULL;
  }
  else
  {
    offsets_array = (uint64_t *)PyArray_GETPTR1((PyArrayObject *)offsets, 0);
    inptr = PyBytes_AsString(data);
    data_end = inptr + PyBytes_Size(data);

    for (i = 0; i < count; i++, offsets_array++)
    {
      current_position = inptr + *offsets_array;
      if (current_position >= data_end)
      {
        return PyLong_FromUnsignedLongLong(max_size);
      }
      memcpy(&vlsd_size, inptr + *offsets_array, 4);
      if (vlsd_size > max_size)
      {
        max_size = vlsd_size;
      }
    }
  }

  return PyLong_FromUnsignedLongLong(max_size);
}

void positions_char(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  char min, max, *indata;
  int32_t *outdata;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (char *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  char *ps;
  double tmin, tmax, *ts, *pt;

  ps = (char *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

void positions_short(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  short min, max, *indata;
  int32_t *outdata;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (short *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  short *ps;
  double tmin, tmax, *ts, *pt;

  ps = (short *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

void positions_long(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  int32_t min, max, *indata;
  int32_t *outdata;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  int32_t *ps;
  double tmin, tmax, *ts, *pt;

  ps = (int32_t *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

void positions_long_long(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  int64_t min, max, *indata;
  int32_t *outdata;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (int64_t *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  int64_t *ps;
  double tmin, tmax, *ts, *pt;

  ps = (int64_t *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

void positions_unsigned_char(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  unsigned char min, max, *indata;
  int32_t *outdata;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (unsigned char *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  unsigned char *ps;
  double tmin, tmax, *ts, *pt;

  ps = (unsigned char *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

void positions_unsigned_short(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  unsigned short min, max, *indata;
  int32_t *outdata;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (unsigned short *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  unsigned short *ps;
  double tmin, tmax, *ts, *pt;

  ps = (unsigned short *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

void positions_unsigned_long(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  uint32_t min, max, *indata;
  int32_t *outdata;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (uint32_t *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  uint32_t *ps;
  double tmin, tmax, *ts, *pt;

  ps = (uint32_t *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

void positions_unsigned_long_long(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  uint64_t min, max, *indata;
  int32_t *outdata;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (uint64_t *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  uint64_t *ps;
  double tmin, tmax, *ts, *pt;

  ps = (uint64_t *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

void positions_float(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  float min, max, *indata = NULL;
  int32_t *outdata = NULL;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (float *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  float *ps;
  double tmin, tmax, *ts, *pt;

  ps = (float *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

void positions_double(PyObject *samples, PyObject *timestamps, PyObject *plot_samples, PyObject *plot_timestamps, PyObject *result, int32_t step, int32_t count, int32_t last)
{
  double min, max, *indata = NULL;
  int32_t *outdata = NULL;
  Py_ssize_t pos_min = 0, pos_max = 0;

  indata = (double *)PyArray_GETPTR1((PyArrayObject *)samples, 0);
  outdata = (int32_t *)PyArray_GETPTR1((PyArrayObject *)result, 0);

  double *ps = NULL;
  double tmin, tmax, *ts = NULL, *pt = NULL;

  ps = (double *)PyArray_GETPTR1((PyArrayObject *)plot_samples, 0);
  pt = (double *)PyArray_GETPTR1((PyArrayObject *)plot_timestamps, 0);
  ts = (double *)PyArray_GETPTR1((PyArrayObject *)timestamps, 0);

  Py_ssize_t current_pos = 0, stop_index = count - 1;
  for (Py_ssize_t i = 0; i < (Py_ssize_t)count; i++)
  {

    pos_min = current_pos;
    pos_max = current_pos;
    min = max = *indata;
    indata++;
    current_pos++;

    tmin = tmax = *ts;
    ts++;

    if ((i != stop_index) || (0 != last))
    {

      for (Py_ssize_t j = 1; j < step; j++, indata++, ts++)
      {
        if (*indata < min)
        {
          min = *indata;
          pos_min = current_pos;
          tmin = *ts;
        }
        else if (*indata > max)
        {
          max = *indata;
          pos_max = current_pos;
          tmax = *ts;
        }

        current_pos++;

        if ((i == stop_index) && (j == last))
          break;
      }
    }

    if (pos_min < pos_max)
    {
      *outdata++ = pos_min;
      *outdata++ = pos_max;

      *ps++ = min;
      *pt++ = tmin;
      *ps++ = max;
      *pt++ = tmax;
    }
    else
    {
      *outdata++ = pos_max;
      *outdata++ = pos_min;

      *ps++ = max;
      *pt++ = tmax;
      *ps++ = min;
      *pt++ = tmin;
    }
  }
}

static PyObject *positions(PyObject *self, PyObject *args)
{
  int32_t count, step, last;
  unsigned char itemsize;
  char *kind;
  Py_ssize_t _size;

  PyObject *samples, *timestamps, *result, *step_obj, *count_obj, *last_obj, *plot_samples, *plot_timestamps;

  if (!PyArg_ParseTuple(args, "OOOOOOOOs#B",
                        &samples, &timestamps, &plot_samples, &plot_timestamps, &result, &step_obj, &count_obj, &last_obj, &kind, &_size, &itemsize))
  {
    return NULL;
  }
  else
  {
    count = PyLong_AsLong(count_obj);
    step = PyLong_AsLong(step_obj);
    last = PyLong_AsLong(last_obj) - 1;

    if (kind[0] == 'u')
    {
      if (itemsize == 1)
        positions_unsigned_char(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
      else if (itemsize == 2)
        positions_unsigned_short(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
      else if (itemsize == 4)
        positions_unsigned_long(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
      else
        positions_unsigned_long_long(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
    }
    else if (kind[0] == 'i')
    {
      if (itemsize == 1)
        positions_char(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
      else if (itemsize == 2)
        positions_short(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
      else if (itemsize == 4)
        positions_long(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
      else
        positions_long_long(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
    }
    else if (kind[0] == 'f')
    {
      if (itemsize == 4)
        positions_float(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
      else
        positions_double(samples, timestamps, plot_samples, plot_timestamps, result, step, count, last);
    }

    Py_INCREF(Py_None);
    return Py_None;
  }
}

static PyObject *get_channel_raw_bytes(PyObject *self, PyObject *args)
{
  Py_ssize_t count, size, actual_byte_count, delta;
  PyObject *data_block, *out;

  Py_ssize_t record_size, byte_offset, byte_count;

  char *inptr, *outptr;

  if (!PyArg_ParseTuple(args, "Onnn", &data_block, &record_size, &byte_offset, &byte_count))
  {
    return NULL;
  }
  else
  {
    if (PyBytes_Check(data_block)) {
      size = PyBytes_Size(data_block);
      inptr = PyBytes_AsString(data_block);
    }
    else {
      size = PyByteArray_Size(data_block);
      inptr = PyByteArray_AsString(data_block);
    }

    if (!record_size)
    {
      out = PyByteArray_FromStringAndSize(NULL, 0);
    }
    else if (record_size < byte_offset + byte_count)
    {
      // the channel can start at or after the end of the record
      actual_byte_count = byte_offset < record_size ? record_size - byte_offset : 0;
      delta = byte_count - actual_byte_count;

      count = size / record_size;

      out = PyByteArray_FromStringAndSize(NULL, count * byte_count);
      outptr = PyByteArray_AsString(out);

      if (actual_byte_count)
        inptr += byte_offset;

      for (Py_ssize_t i = 0; i < count; i++)
      {
        for (Py_ssize_t j = 0; j < actual_byte_count; j++)
          *outptr++ = *inptr++;

        inptr += record_size - actual_byte_count;
        for (Py_ssize_t j = 0; j < delta; j++)
        {
          *outptr++ = '\0';
        }
      }
    }
    else
    {
      count = size / record_size;

      out = PyByteArray_FromStringAndSize(NULL, count * byte_count);
      outptr = PyByteArray_AsString(out);

      inptr += byte_offset;

      delta = record_size - byte_count;

      for (Py_ssize_t i = 0; i < count; i++)
      {
        for (Py_ssize_t j = 0; j < byte_count; j++)
          *outptr++ = *inptr++;
        inptr += delta;
      }
    }

    data_block = NULL;

    return out;
  }
}

static PyObject *get_invalidation_bits_array(PyObject *self, PyObject *args)
{
  Py_ssize_t count, size, actual_byte_count, delta, invalidation_pos, invalidation_size;
  PyObject *data_block, *out;

  Py_ssize_t record_size, byte_offset, byte_count, cycles;
  int one_piece=0;
  bool all_valid = true;

  uint8_t mask, *inptr, *outptr;

  if (!PyArg_ParseTuple(args, "Onnnp", &data_block, &invalidation_size, &invalidation_pos, &cycles, &one_piece))
  {
    return NULL;
  }
  else
  {
    if (PyBytes_Check(data_block)) {
      size = PyBytes_Size(data_block);
      inptr = (uint8_t *)PyBytes_AsString(data_block);
    }
    else {
      size = PyByteArray_Size(data_block);
      inptr = (uint8_t *)PyByteArray_AsString(data_block);
    }

    if ((invalidation_size >0) && (size >0)) {
      // the bit must lie inside the invalidation bytes of a record
      if ((invalidation_pos < 0) || (invalidation_pos / 8 >= invalidation_size)) {
        PyErr_Format(PyExc_ValueError, "invalidation bit position %zd is outside the %zd invalidation bytes",
                     invalidation_pos, invalidation_size);
        return NULL;
      }

      count = size / invalidation_size;

      byte_offset = invalidation_pos / 8;
      mask = (uint8_t ) (1 << (invalidation_pos % 8));

      inptr += byte_offset;

      npy_intp dims[1];
      dims[0] = count;
      out = PyArray_EMPTY(1, dims, NPY_BOOL, 0);
      outptr = (uint8_t *)PyArray_GETPTR1((PyArrayObject *)out, 0);

      for (int i=0; i<count; i++) {
        if ((*inptr) & mask) {
          all_valid = false;
          *outptr++ = 1;
        }
        else {
          *outptr++ = 0;
        }
        inptr += invalidation_size;
      }

      if (one_piece && all_valid) {
        Py_DECREF(out);
        out = Py_None;
        Py_INCREF(Py_None);
      }
    }
    else {
      npy_intp dims[1];
      dims[0] = cycles;
      out = PyArray_ZEROS(1, dims, NPY_BOOL, 0);
    }

    return out;
  }
}


static PyObject *get_invalidation_bits_array_C(uint8_t * data, int64_t cycles, int64_t invalidation_pos, int64_t invalidation_size)
{
  if (invalidation_pos < 0) {
    Py_INCREF(Py_None);
    return Py_None;
  }

  else {

    PyObject *out=NULL;
    uint8_t mask, *inptr, *outptr;
    bool all_valid = true;

    mask = (uint8_t ) (1 << (invalidation_pos % 8));
    inptr = data + invalidation_pos / 8;

    npy_intp dims[1];
    dims[0] = cycles;
    out = PyArray_EMPTY(1, dims, NPY_BOOL, 0);
    if (!out) return NULL;
    outptr = (uint8_t *)PyArray_GETPTR1((PyArrayObject *)out, 0);

    for (int i=0; i<cycles; i++) {
      if ((*inptr) & mask) {
        all_valid = false;
        *outptr++ = 1;
      }
      else {
        *outptr++ = 0;
      }
      inptr += invalidation_size;
    }

    if (all_valid) {
      Py_DECREF(out);
      Py_INCREF(Py_None);
      return Py_None;
    }
    else {
      return out;
    }
  }
}


typedef struct MyData {
  uint8_t * inptr;
  uint8_t * outptr;
  Py_ssize_t record_size;
  Py_ssize_t byte_offset;
  Py_ssize_t byte_count;
  Py_ssize_t cycles;
} MYDATA, *PMYDATA;

typedef struct ChannelInfo {
  PMYDATA data;
  Py_ssize_t count;
  Py_ssize_t idx;
  Py_ssize_t thread_count;
} MyChannelInfo, *PMyChannelInfo;


#ifdef _WIN32
DWORD WINAPI get_channel_raw_bytes_C(LPVOID lpParam)
#else
void * get_channel_raw_bytes_C(void *lpParam)
#endif
{
  Py_ssize_t count, actual_byte_count, delta, thread_count;
  PMYDATA data;
  PMyChannelInfo indata;
  indata = (PMyChannelInfo) lpParam;

  Py_ssize_t signal_count, thread_idx;
  signal_count = indata->count;
  thread_idx = indata->idx;
  thread_count = indata->thread_count;
  data = indata->data;
  for (Py_ssize_t i = 0; i<thread_idx; i++, data++);

  uint8_t *outptr, *inptr;

  for (int idx = thread_idx; idx < signal_count; idx += thread_count) {
    if (data->record_size < data->byte_offset + data->byte_count)
    {
      inptr = data->inptr;
      // the channel can start at or after the end of the record
      actual_byte_count = data->byte_offset < data->record_size ? data->record_size - data->byte_offset : 0;
      delta = data->byte_count - actual_byte_count;

      count = data->cycles;

      outptr = data->outptr;
      if (actual_byte_count)
        inptr += data->byte_offset;

      for (Py_ssize_t i = 0; i < count; i++)
      {
        for (Py_ssize_t j = 0; j < actual_byte_count; j++)
          *outptr++ = *inptr++;

        inptr += data->record_size - actual_byte_count;
        for (Py_ssize_t j = 0; j < delta; j++)
        {
          *outptr++ = 0;
        }
      }
    }
    else
    {
      inptr = data->inptr;
      count = data->cycles;
      outptr = data->outptr;
      inptr += data->byte_offset;

      delta = data->record_size - data->byte_count;

      for (Py_ssize_t i = 0; i < count; i++)
      {
        for (Py_ssize_t j = 0; j < data->byte_count; j++)
          *outptr++ = *inptr++;
        inptr += delta;
      }
    }

    for (Py_ssize_t i = 0; i<thread_count; i++, data++);
  }

  THREAD_RETURN_NULL();
}


static PyObject *get_channel_raw_bytes_parallel(PyObject *self, PyObject *args)
{
  Py_ssize_t count, size, actual_byte_count, delta, cycles;
  PyObject *data_block, *out, *signals, *obj;

  Py_ssize_t record_size, byte_offset, byte_count;
  Py_ssize_t signal_count, thread_count=11, remaining_signals, thread_pos;

  uint8_t *inptr, *outptr;
  int is_list;

  PMYDATA pDataArray;
  PMyChannelInfo ch_info;

  if (!PyArg_ParseTuple(args, "OnO|n", &data_block, &record_size, &signals, &thread_count))
  {
    return NULL;
  }
  else
  {

#ifdef _WIN32
    HANDLE  *hThreads;
    DWORD   *dwThreadIdArray;
    hThreads = (HANDLE  *) malloc(sizeof(HANDLE) * thread_count);
    dwThreadIdArray = (DWORD  *) malloc(sizeof(DWORD) * thread_count);
#else
    pthread_t * dwThreadIdArray;
    dwThreadIdArray = (pthread_t  *) malloc(sizeof(pthread_t) * thread_count);
#endif

    if (PyBytes_Check(data_block)) {
      size = PyBytes_Size(data_block);
      inptr = PyBytes_AsString(data_block);
    }
    else {
      size = PyByteArray_Size(data_block);
      inptr = PyByteArray_AsString(data_block);
    }

    // no records without a record size, like get_channel_raw_bytes
    cycles = record_size ? size / record_size : 0;

    is_list = PyList_Check(signals);
    if (is_list) {
      signal_count = PyList_Size(signals);
    }
    else {
      signal_count = PyTuple_Size(signals);
    }

    if (signal_count < thread_count) {
      thread_count = signal_count;
    }

    pDataArray = (PMYDATA) malloc(sizeof(MYDATA) * signal_count);
    ch_info = (PMyChannelInfo) malloc(sizeof(MyChannelInfo) * thread_count);
    for (int i=0; i<thread_count; i++) {
      ch_info[i].data = pDataArray;
      ch_info[i].count = signal_count;
      ch_info[i].idx = i;
      ch_info[i].thread_count = thread_count;
    }

    out = PyList_New(signal_count);

    for (int i=0; i<signal_count; i++) {
      if (is_list) {
        obj = PyList_GetItem(signals, i);
      }
      else {
        obj = PyTuple_GetItem(signals, i);
      }

      if (PyList_Check(obj)) {
        byte_offset = PyLong_AsSsize_t(PyList_GetItem(obj, 0));
        byte_count = PyLong_AsSsize_t(PyList_GetItem(obj, 1));
      }
      else {
        byte_offset = PyLong_AsSsize_t(PyTuple_GetItem(obj, 0));
        byte_count = PyLong_AsSsize_t(PyTuple_GetItem(obj, 1));
      }

      pDataArray[i].inptr = (uint8_t *)inptr;
      pDataArray[i].record_size = record_size;
      pDataArray[i].byte_offset = byte_offset;
      pDataArray[i].byte_count = byte_count;
      pDataArray[i].cycles = cycles;

      obj = PyByteArray_FromStringAndSize(NULL, byte_count * cycles);
      pDataArray[i].outptr= (uint8_t *) PyByteArray_AsString(obj);

      PyList_SetItem(
        out,
        i,
        obj
      );

    }

    Py_BEGIN_ALLOW_THREADS

#ifdef _WIN32
    for (int i=0; i< thread_count; i++) {
      hThreads[i] = CreateThread(
                      NULL,
                      0,
                      get_channel_raw_bytes_C,
                      &ch_info[i],
                      0,
                      &dwThreadIdArray[i]
                    );
    }

    /* one wait per thread, WaitForMultipleObjects takes at most 64 handles */
    for (int i=0; i< thread_count; i++) {
      WaitForSingleObject(hThreads[i], INFINITE);
      CloseHandle(hThreads[i]);
    }
#else
    for (int i=0; i< thread_count; i++) {
      pthread_create(&(dwThreadIdArray[i]), NULL, get_channel_raw_bytes_C, &ch_info[i]);
    }
    for (int i=0; i< thread_count; i++) {
      pthread_join(dwThreadIdArray[i], NULL);
    }
#endif

    Py_END_ALLOW_THREADS

    free(pDataArray);
    free(ch_info);
#ifdef _WIN32
    free(hThreads);
    free(dwThreadIdArray);
#else
    free(dwThreadIdArray);
#endif

    return out;
  }
}


struct dtype
{
  char *data;
  int64_t itemsize;
};


#ifdef _WIN32
DWORD WINAPI data_block_from_arrays_C(LPVOID lpParam)
#else
void * data_block_from_arrays_C(void *lpParam)
#endif
{
  Py_ssize_t size, thread_count;
  PyObject *data_blocks, *out = NULL, *item, *array, *copy_array, *itemsize, *cycles_obj;

  char *read_pos = NULL, *write_pos = NULL;
  Py_ssize_t total_size = 0, record_size = 0,
             cycles, byte_count = 0, step;
  Py_ssize_t isize = 0, offset = 0;

  PMYDATA data;
  PMyChannelInfo indata;
  indata = (PMyChannelInfo) lpParam;

  Py_ssize_t signal_count, thread_idx;
  signal_count = indata->count;
  thread_idx = indata->idx;
  data = indata->data;
  thread_count= indata->thread_count;
  for (Py_ssize_t i = 0; i<thread_idx; i++, data++);

  uint8_t *outptr, *inptr;

  for (Py_ssize_t idx = thread_idx; idx < signal_count; idx += thread_count) {
    record_size = data->record_size;
    step = record_size - data->byte_count;
    cycles = data->cycles;
    byte_count = data->byte_count;
    inptr = data->inptr;

    if (!record_size) continue;

    outptr = data->outptr + data->byte_offset;

    for (Py_ssize_t i=0; i <cycles; i++) {
      for (Py_ssize_t k = 0; k < byte_count; k++)
        *outptr++ = *inptr++;
      outptr += step;
    }

    for (Py_ssize_t i = 0; i<thread_count; i++, data++);
  }

  THREAD_RETURN_NULL();
}


static PyObject *data_block_from_arrays(PyObject *self, PyObject *args)
{
  Py_ssize_t signal_count, thread_count=11;
  PyObject *data_blocks, *out = NULL, *item, *array, *copy_array, *cycles_obj;

  char *outptr;
  char *read_pos = NULL, *write_pos = NULL;
  Py_ssize_t total_size = 0, record_size = 0,
             cycles, step = 0;
  Py_ssize_t isize = 0, offset = 0,byte_count;
  int is_list;
  uint8_t* inptr;

  PMYDATA pDataArray;
  PMyChannelInfo ch_info;

  if (!PyArg_ParseTuple(args, "OO|n", &data_blocks, &cycles_obj, &thread_count))
  {
    return NULL;
  }
  else
  {
    cycles = PyLong_AsSsize_t(cycles_obj);
    if (PyErr_Occurred())
      return NULL;
    if (cycles < 0) {
      PyErr_SetString(PyExc_ValueError, "cycles must be non-negative");
      return NULL;
    }
    if (thread_count <= 0) {
      PyErr_SetString(PyExc_ValueError, "thread_count must be positive");
      return NULL;
    }

    is_list = PyList_Check(data_blocks);
    if (!is_list && !PyTuple_Check(data_blocks)) {
      PyErr_SetString(PyExc_TypeError, "data_blocks must be a list or tuple");
      return NULL;
    }
    signal_count = is_list ? PyList_Size(data_blocks) : PyTuple_Size(data_blocks);

    /* Validate every input before allocating output or starting copy threads. */
    for (Py_ssize_t i=0; i<signal_count; i++) {
      Py_ssize_t available;
      item = is_list ? PyList_GetItem(data_blocks, i) : PyTuple_GetItem(data_blocks, i);
      if (PyList_Check(item)) {
        if (PyList_Size(item) != 2) {
          PyErr_SetString(PyExc_ValueError, "data block must contain a buffer and byte count");
          return NULL;
        }
        array = PyList_GetItem(item, 0);
        byte_count = PyLong_AsSsize_t(PyList_GetItem(item, 1));
      }
      else if (PyTuple_Check(item)) {
        if (PyTuple_Size(item) != 2) {
          PyErr_SetString(PyExc_ValueError, "data block must contain a buffer and byte count");
          return NULL;
        }
        array = PyTuple_GetItem(item, 0);
        byte_count = PyLong_AsSsize_t(PyTuple_GetItem(item, 1));
      }
      else {
        PyErr_SetString(PyExc_TypeError, "data block must be a list or tuple");
        return NULL;
      }
      if (PyErr_Occurred())
        return NULL;
      if (byte_count < 0) {
        PyErr_SetString(PyExc_ValueError, "byte count must be non-negative");
        return NULL;
      }

      if (PyByteArray_Check(array))
        available = PyByteArray_Size(array);
      else if (PyBytes_Check(array))
        available = PyBytes_Size(array);
      else if (PyArray_Check(array))
        available = PyArray_NBYTES((PyArrayObject *)array);
      else {
        PyErr_SetString(PyExc_TypeError, "data block buffer must be bytes, bytearray or an ndarray");
        return NULL;
      }
      if (cycles && available != byte_count * cycles) {
        PyErr_Format(PyExc_ValueError, "data block size=%zd for signal %zd does not match %zd records of %zd bytes",
                     available, i, cycles, byte_count);
        return NULL;
      }
      if (byte_count > PY_SSIZE_T_MAX - record_size) {
        PyErr_SetString(PyExc_OverflowError, "record size is too large");
        return NULL;
      }
      record_size += byte_count;
    }
    if (cycles && record_size > PY_SSIZE_T_MAX / cycles) {
      PyErr_SetString(PyExc_OverflowError, "data block size is too large");
      return NULL;
    }
    if (signal_count < thread_count)
      thread_count = signal_count;

#ifdef _WIN32
    HANDLE  *hThreads;
    DWORD   *dwThreadIdArray;
    hThreads = (HANDLE  *) malloc(sizeof(HANDLE) * thread_count);
    dwThreadIdArray = (DWORD  *) malloc(sizeof(DWORD) * thread_count);
#else
    pthread_t * dwThreadIdArray;
    dwThreadIdArray = (pthread_t  *) malloc(sizeof(pthread_t) * thread_count);
#endif
    if (!signal_count)
    {
      out = PyByteArray_FromStringAndSize(NULL, 0);
    }
    else
    {
      pDataArray = (PMYDATA) malloc(sizeof(MYDATA) * signal_count);
      ch_info = (PMyChannelInfo) malloc(sizeof(MyChannelInfo) * thread_count);

      total_size = 0;
      for (int i=0; i<thread_count; i++) {
        ch_info[i].data = pDataArray;
        ch_info[i].count = signal_count;
        ch_info[i].idx = i;
        ch_info[i].thread_count = thread_count;
      }

      for (int i=0; i<signal_count; i++) {
        if (is_list) {
          item = PyList_GetItem(data_blocks, i);
        }
        else {
          item = PyTuple_GetItem(data_blocks, i);
        }

        if (PyList_Check(item)) {
          array = PyList_GetItem(item, 0);
          byte_count = PyLong_AsSsize_t(PyList_GetItem(item, 1));
        }
        else {
          array = PyTuple_GetItem(item, 0);
          byte_count = PyLong_AsSsize_t(PyTuple_GetItem(item, 1));
        }

        if (PyByteArray_Check(array)) {
          inptr = (uint8_t *) PyByteArray_AsString(array);
        }
        else if (PyBytes_Check(array)) {
          inptr = (uint8_t *) PyBytes_AsString(array);
        }
        else {
          if (!PyArray_IS_C_CONTIGUOUS((PyArrayObject *) array))
          {
            copy_array = PyArray_NewCopy((PyArrayObject *)array, NPY_CORDER);
            array = copy_array;
            copy_array = NULL;
          }
          inptr = (uint8_t *)PyArray_BYTES((PyArrayObject *)array);
        }


        pDataArray[i].inptr = inptr;
        pDataArray[i].cycles = cycles;
        pDataArray[i].byte_offset = total_size;
        pDataArray[i].byte_count = byte_count;

        total_size += byte_count;
      }

      record_size = total_size;
      total_size *= cycles;

      out = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)total_size);
      if (!out)
        return NULL;
      outptr = PyByteArray_AsString(out);

      for (int i=0; i<signal_count; i++) {
        pDataArray[i].record_size = record_size;
        pDataArray[i].outptr=outptr;
      }

      Py_BEGIN_ALLOW_THREADS

#ifdef _WIN32
      for (int i=0; i< thread_count; i++) {
        hThreads[i] = CreateThread(
                        NULL,
                        0,
                        data_block_from_arrays_C,
                        &ch_info[i],
                        0,
                        &dwThreadIdArray[i]
                      );
      }

      for (int i=0; i< thread_count; i++) {
        WaitForSingleObject(hThreads[i], INFINITE);
        CloseHandle(hThreads[i]);
      }
#else
      for (int i=0; i< thread_count; i++) {
        pthread_create(&(dwThreadIdArray[i]), NULL, data_block_from_arrays_C, &ch_info[i]);
      }
      for (int i=0; i< thread_count; i++) {
        pthread_join(dwThreadIdArray[i], NULL);
      }
#endif

      Py_END_ALLOW_THREADS

      free(pDataArray);
      free(ch_info);
    }

#ifdef _WIN32
    free(hThreads);
    free(dwThreadIdArray);
#else
    free(dwThreadIdArray);
#endif

    return out;
  }
}


static PyObject *get_idx_with_edges(PyObject *self, PyObject *args)
{
  Py_ssize_t i = 0;
  PyObject *idx = NULL;
  PyArrayObject *result = NULL;

  uint8_t *out_array, *idx_array, previous = 1, current = 0;

  if (!PyArg_ParseTuple(args, "O", &idx))
  {
    return NULL;
  }
  else
  {
    npy_intp dims[1], count;
    count = PyArray_SIZE((PyArrayObject *)idx);
    dims[0] = count;
    result = (PyArrayObject *)PyArray_ZEROS(1, dims, NPY_BOOL, 0);

    idx_array = (uint8_t *)PyArray_GETPTR1((PyArrayObject *)idx, 0);
    out_array = (uint8_t *)PyArray_GETPTR1(result, 0);

    for (i = 0; i < count; i++, idx_array++, out_array++)
    {
      current = *idx_array;
      if (current)
      {
        if (current != previous)
        {
          *(out_array - 1) = 1;
        }
        *out_array = 1;
      }
      else
      {
        if (current != previous && i)
        {
          *(out_array - 1) = 0;
        }
      }
      previous = current;
    }
  }

  return (PyObject *)result;
}

static PyObject *reverse_transposition(PyObject *self, PyObject *args)
{
  Py_ssize_t i = 0, j = 0;
  Py_ssize_t count, lines = 0, cols = 0;
  PyObject *data, *values;
  char *read, *write_original, *write;

  if (!PyArg_ParseTuple(args, "Onn", &data, &lines, &cols))
  {
    return NULL;
  }
  else
  {
    if (PyBytes_Check(data))
    {
      read = PyBytes_AsString(data);
      count = PyBytes_Size(data);
    }
    else
    {
      read = PyByteArray_AsString(data);
      count = PyByteArray_Size(data);
    }

    values = PyBytes_FromStringAndSize(NULL, count);
    write = PyBytes_AsString(values);

    count -= lines * cols;

    write_original = write;

    for (j = 0; j < (Py_ssize_t)cols; j++)
    {
      write = write_original + j;
      for (i = 0; i < (Py_ssize_t)lines; i++)
      {
        *write = *read++;
        write += cols;
      }
    }

    if (count)
      memcpy(write_original + (Py_ssize_t)(lines * cols), read, (Py_ssize_t)count);

    return values;
  }
}

static PyObject *bytes_dtype_size(PyObject *self, PyObject *args)
{
  Py_ssize_t i = 0, j = 0;
  Py_ssize_t count, size = 0, current_size=0;
  PyObject *data, *values, **pointer;
  char *read, *write_original, *write;
  bool all_bytes = true;

  if (!PyArg_ParseTuple(args, "O", &data))
  {
    return NULL;
  }
  else
  {
    count = (Py_ssize_t) *PyArray_SHAPE((PyArrayObject *)data);
    pointer = (PyObject **)PyArray_GETPTR1((PyArrayObject *)data, 0);
    for (i=0; i<count; i++, pointer++) {
      if (!PyBytes_Check(*pointer)) {
        all_bytes = false;
        size = -1;
        break;
      }

      current_size = PyBytes_Size(*pointer);

      if (current_size > size) size = current_size;
    }

    return PyLong_FromSsize_t(size);
  }
}


void transpose(uint8_t * restrict dst, uint8_t * restrict src, uint64_t p, uint64_t n, size_t block) {
  for (size_t i = 0; i < n; i += block) {
    for(size_t j = 0; j < p; ++j) {
      for(size_t b = 0; b < block && i + b < n; ++b) {
        dst[j*n + i + b] = src[(i + b)*p + j];
      }
    }
  }
}



typedef struct InfoBlock {
  int64_t address;
  int64_t original_size;
  int64_t compressed_size;
  int64_t block_limit;
  int64_t record_offset;
  Py_ssize_t param;
  Py_ssize_t block_type;
  Py_ssize_t idx;
  Py_ssize_t count;

} InfoBlock, *PtrInfoBlock;


typedef struct SignalInfo {
  int64_t byte_offset;
  int64_t byte_count;
  int64_t invalidation_bit_position;
  uint8_t *data;
  PyObject *obj;
} SignalInfo, *PtrSignalInfo;


typedef struct ProcessesingBlock {

  PtrInfoBlock block_info;
  Py_ssize_t block_count;
  struct SignalInfo *signals;
  Py_ssize_t signal_count;
  Py_ssize_t record_size;
  Py_ssize_t idx;
  char * inptr0;
  char * inptr1;

#if defined(_WIN32)
  HANDLE bytes_ready_0;
  HANDLE block_ready_0;
  HANDLE bytes_ready_1;
  HANDLE block_ready_1;
  wchar_t * file_name;
#else
  char * file_name;
  pthread_cond_t   bytes_ready_0;
  pthread_cond_t   bytes_ready_1;
  pthread_cond_t  block_ready_0;
  pthread_cond_t  block_ready_1;
  pthread_mutex_t   bytes_ready_lock_0;
  pthread_mutex_t   block_ready_lock_0;
  pthread_mutex_t   bytes_ready_lock_1;
  pthread_mutex_t   block_ready_lock_1;
  bool bytes_really_ready_0;
  bool block_really_ready_0;
  bool bytes_really_ready_1;
  bool block_really_ready_1;

#endif

  uint8_t thread_count;

} ProcessesingBlock, *PtrProcessesingBlock;


#ifdef _WIN32
DWORD WINAPI get_channel_raw_bytes_complete_decompress_thread(LPVOID lpParam)
#else
void * get_channel_raw_bytes_complete_decompress_thread(void *lpParam)
#endif
{
  Py_ssize_t count, byte_count, byte_offset, actual_byte_count, delta, thread_count, param, block_type;
  int64_t original_size, compressed_size, record_offset, block_limit, cycles, current_uncompressed_size=0, current_out_size=0, max_cycles=0;
  PtrProcessesingBlock thread_info;
  thread_info = (PtrProcessesingBlock) lpParam;
  InfoBlock block_info;

  Py_ssize_t signal_count, thread_idx, record_size, in_size, cols, lines;

  record_size = thread_info->record_size;

  int result, end_of_frame=0;
  clock_t start, end;
  double t1=0, t2=0, t3=0, t4=0, t5=0, t6=0, t7=0;

  uint8_t *outptr, *inptr, *write;
  uint8_t *pUncomp=NULL, *pUncompTr=NULL, *read, *data_ptr;

  char * destination_cursor;
  char * source_cursor, *source_end ;
  size_t destination_written;
  size_t destination_write;
  size_t destination_size;
  size_t source_remain;
  size_t source_read;

  bool on_inptr0 = true;

  for (int block_idx=thread_info->idx; block_idx<thread_info->block_count; block_idx+=thread_info->thread_count) {

    block_info = thread_info->block_info[block_idx];

#if defined(_WIN32)

    if (on_inptr0) {
      WaitForSingleObject(thread_info->bytes_ready_0, INFINITE);
      ResetEvent(thread_info->bytes_ready_0);
      inptr = (uint8_t *) thread_info->inptr0;
    }
    else {
      WaitForSingleObject(thread_info->bytes_ready_1, INFINITE);
      ResetEvent(thread_info->bytes_ready_1);
      inptr = (uint8_t *) thread_info->inptr1;
    }
#else

    if (on_inptr0) {
      pthread_mutex_lock(&thread_info->bytes_ready_lock_0);
      while (!thread_info->bytes_really_ready_0)
        pthread_cond_wait(&thread_info->bytes_ready_0, &thread_info->bytes_ready_lock_0);
      thread_info->bytes_really_ready_0 = false;
      pthread_mutex_unlock(&thread_info->bytes_ready_lock_0);

      inptr = (uint8_t *) thread_info->inptr0;
    }
    else {
      pthread_mutex_lock(&thread_info->bytes_ready_lock_1);
      while (!thread_info->bytes_really_ready_1)
        pthread_cond_wait(&thread_info->bytes_ready_1, &thread_info->bytes_ready_lock_1);
      thread_info->bytes_really_ready_1 = false;
      pthread_mutex_unlock(&thread_info->bytes_ready_lock_1);

      inptr = (uint8_t *) thread_info->inptr1;
    }

#endif

    /* printf("Thr %d of %d  processing %d signals\n", thread_info->idx, thread_info->thread_count, thread_info->signal_count);
    printf("Block %d of %d\n", block_idx, thread_info->block_count);
    printf("Block type=%d\n", block_info.block_type);
    printf("Block limit=%d\n", block_info.block_limit);
    printf("Block original_size %d\n", block_info.original_size);
    printf("Block compressed_size=%d\n", block_info.compressed_size);
    printf("Block param=%d\n", block_info.param);
    printf("Block record_offset=%d\n", block_info.record_offset); */

    original_size = block_info.original_size;
    compressed_size = block_info.compressed_size;
    param = block_info.param;
    block_type = block_info.block_type;
    record_offset = block_info.record_offset;

    count = original_size / record_size;

    if (block_info.block_limit >= 0) {
      cycles = block_info.block_limit / record_size ;
    }
    else {
      cycles = count;
    }

    if (block_type == 0) {
      // no compression
      data_ptr = inptr;
    }
    else if ((block_type == 1) || (block_type == 2)) {
      // zlib deflate compression with or without transposition

      // decompress
      if (original_size > current_uncompressed_size) {
        //printf("\tThr %d new ptr\n", thread_info->idx);
        if (pUncomp) free(pUncomp);
        pUncomp = (uint8_t *) malloc(original_size);
        //if (!pUncomp) printf("\tThr %d pUncomp error\n", thread_info->idx);
        current_uncompressed_size=original_size;
      }
      //printf("\tThr %d start decompress %p %d\n", thread_info->idx, inptr, compressed_size);
      struct libdeflate_decompressor *decompressor = libdeflate_alloc_decompressor();
      libdeflate_zlib_decompress(decompressor,
                                 inptr, compressed_size,
                                 pUncomp, original_size,
                                 NULL);
      libdeflate_free_decompressor(decompressor);

      //printf("\tThr %d decmpressed\n", thread_info->idx);

      // reverse transposition
      if (block_type == 2) {
        cols = param;
        lines = original_size / cols;

        if (current_out_size < original_size) {
          //printf("\tThr %d new trtrtrptr\n", thread_info->idx);
          if (pUncompTr) free(pUncompTr);
          pUncompTr = (uint8_t *) malloc(original_size);
          //if (!pUncompTr) printf("\tThr %d pUncompTr error\n", thread_info->idx);
          current_out_size = original_size;
        }

        start = clock();
        read = pUncomp;
        for (int j = 0; j < (Py_ssize_t)cols; j++)
        {
          write = pUncompTr + j;
          for (int i = 0; i < (Py_ssize_t)lines; i++)
          {
            *write = *read++;
            write += cols;
          }
        }
        end = clock();
        t7 += end - start;


        data_ptr = pUncompTr;

        //printf("\tThr %d transposed\n", thread_info->idx);

      }
      else {
        data_ptr = pUncomp;
      }
    }
    else if ((block_type == 3) || (block_type == 4)) {
      // LZ with or without transposition

      // decompress
      if (original_size > current_uncompressed_size) {
        //printf("\tThr %d new ptr\n", thread_info->idx);
        if (pUncomp) free(pUncomp);
        pUncomp = (uint8_t *) malloc(original_size);
        //if (!pUncomp) printf("\tThr %d pUncomp error\n", thread_info->idx);
        current_uncompressed_size=original_size;
      }

      destination_cursor = pUncomp;
      source_cursor = inptr;
      destination_size = original_size;
      destination_write = destination_size;
      destination_written = 0;
      source_read = compressed_size;
      source_end = inptr + compressed_size;
      source_remain = compressed_size;

      LZ4F_decompressOptions_t options;
      memset(&options, 0, sizeof options);
      options.stableDst = 1;

      LZ4F_dctx* dctx;
      { size_t const dctxStatus = LZ4F_createDecompressionContext(&dctx, LZ4F_VERSION);
        if (LZ4F_isError(dctxStatus)) {
          snprintf(err_string, 1024, "LZ4F_dctx creation error: %s\n\0", LZ4F_getErrorName(dctxStatus));
          THREAD_RETURN_NULL();
        }
      }

      LZ4F_frameInfo_t info;
      size_t consumedSize = 0;
      { size_t const fires = LZ4F_getFrameInfo(dctx, &info, source_cursor, &source_read);
        if (LZ4F_isError(fires)) {
          snprintf(err_string, 1024, "LZ4F_getFrameInfo error: %s\n\0", LZ4F_getErrorName(fires));
          THREAD_RETURN_NULL();
        }
      }

      source_cursor += source_read;
      source_remain -= source_read;

      source_read = source_remain;

      while (1)
      {
        result = LZ4F_decompress (dctx,
                                  destination_cursor,
                                  &destination_write,
                                  source_cursor,
                                  &source_read,
                                  &options);

        if (LZ4F_isError (result))
        {
          snprintf(err_string, 1024, "LZ4F_decompress failed with code: %s\n\0", LZ4F_getErrorName(result));
          THREAD_RETURN_NULL();
        }

        destination_written += destination_write;
        source_cursor += source_read;
        source_read = source_end - source_cursor;
        if ((result == 0) || (source_cursor == source_end) ) break;

        destination_cursor = (char *) (pUncomp + destination_written);
        destination_write = destination_size - destination_written;
      }

      LZ4F_freeDecompressionContext (dctx);

      // reverse transposition
      if (block_type == 4) {
        cols = param;
        lines = original_size / cols;

        if (current_out_size < original_size) {
          //printf("\tThr %d new trtrtrptr\n", thread_info->idx);
          if (pUncompTr) free(pUncompTr);
          pUncompTr = (uint8_t *) malloc(original_size);
          //if (!pUncompTr) printf("\tThr %d pUncompTr error\n", thread_info->idx);
          current_out_size = original_size;
        }

        start = clock();
        read = pUncomp;
        for (int j = 0; j < (Py_ssize_t)cols; j++)
        {
          write = pUncompTr + j;
          for (int i = 0; i < (Py_ssize_t)lines; i++)
          {
            *write = *read++;
            write += cols;
          }
        }
        end = clock();
        t7 += end - start;

        data_ptr = pUncompTr;

        //printf("\tThr %d transposed\n", thread_info->idx);

      }
      else {
        data_ptr = pUncomp;
      }

    }

    else if ((block_type == 5) || (block_type == 6)) {
      // Zstd with or without transposition

      // decompress
      if (original_size > current_uncompressed_size) {
        //printf("\tThr %d new ptr\n", thread_info->idx);
        if (pUncomp) free(pUncomp);
        pUncomp = (uint8_t *) malloc(original_size);
        //if (!pUncomp) printf("\tThr %d pUncomp error\n", thread_info->idx);
        current_uncompressed_size=original_size;
      }

      size_t const dSize = ZSTD_decompress(pUncomp, original_size, inptr, compressed_size);
      if (dSize != original_size)
      {
        snprintf(err_string, 1024, "ZSTD_decompress failed\n\0");
        THREAD_RETURN_NULL();
      }

      // reverse transposition
      if (block_type == 6) {
        cols = param;
        lines = original_size / cols;

        if (current_out_size < original_size) {
          //printf("\tThr %d new trtrtrptr\n", thread_info->idx);
          if (pUncompTr) free(pUncompTr);
          pUncompTr = (uint8_t *) malloc(original_size);
          //if (!pUncompTr) printf("\tThr %d pUncompTr error\n", thread_info->idx);
          current_out_size = original_size;
        }

        start = clock();
        read = pUncomp;
        for (int j = 0; j < (Py_ssize_t)cols; j++)
        {
          write = pUncompTr + j;
          for (int i = 0; i < (Py_ssize_t)lines; i++)
          {
            *write = *read++;
            write += cols;
          }
        }
        end = clock();
        t7 += end - start;

        data_ptr = pUncompTr;

        //printf("\tThr %d transposed\n", thread_info->idx);

      }
      else {
        data_ptr = pUncomp;
      }

    }

    // printf("\tThr %d %d %d\n", thread_info->idx, cycles, max_cycles);

    for (int i =0; i<thread_info->signal_count; i++) {
      byte_offset = thread_info->signals[i].byte_offset;
      byte_count = thread_info->signals[i].byte_count;

      write = thread_info->signals[i].data + record_offset * byte_count;

      if (record_size < byte_offset + byte_count)
      {
        // the channel can start at or after the end of the record
        actual_byte_count = byte_offset < record_size ? record_size - byte_offset : 0;
        delta = byte_count - actual_byte_count;

        read = data_ptr;
        if (actual_byte_count)
          read += byte_offset;

        for (Py_ssize_t j = 0; j < cycles; j++)
        {
          memcpy(write, read, actual_byte_count);
          memset(write + actual_byte_count, 0, delta);
          write += byte_count;
          read += record_size;
        }
      }
      else
      {
        read = data_ptr + byte_offset;

        for (Py_ssize_t j = 0; j < cycles; j++)
        {
          memcpy(write, read, byte_count);
          write += byte_count;
          read += record_size;
        }
      }
    }

#if defined(_WIN32)
    if (on_inptr0) {
      SetEvent(thread_info->block_ready_0);
      on_inptr0 = false;
    }
    else {
      SetEvent(thread_info->block_ready_1);
      on_inptr0 = true;
    }
#else
    if (on_inptr0) {
      pthread_mutex_lock(&thread_info->block_ready_lock_0);
      thread_info->block_really_ready_0 = true;
      pthread_cond_signal(&thread_info->block_ready_0);
      pthread_mutex_unlock(&thread_info->block_ready_lock_0);

      on_inptr0 = false;
    }
    else {
      pthread_mutex_lock(&thread_info->block_ready_lock_1);
      thread_info->block_really_ready_1 = true;
      pthread_cond_signal(&thread_info->block_ready_1);
      pthread_mutex_unlock(&thread_info->block_ready_lock_1);

      on_inptr0 = true;
    }
#endif
    // printf("\tThr %d set event\n", thread_info->idx);
  }

  if (pUncomp) free(pUncomp);
  if (pUncompTr) free(pUncompTr);
  //printf("IDX=%d t1=%lf t2=%lf t3=%lf t4=%lf t5=%lf t6=%lf t7=%lf\n", thread_info->idx, t1, t2, t3, t4, t5, t6, t7);
  THREAD_RETURN_NULL();
}


#if defined(_WIN32)
DWORD WINAPI get_channel_raw_bytes_complete_C(LPVOID lpParam)
{
  Py_ssize_t count, byte_count, byte_offset, delta, thread_count, param, block_type;
  int64_t original_size, compressed_size, record_offset, block_limit, cycles, current_uncompressed_size=0, current_out_size=0, max_cycles=0;
  PtrProcessesingBlock thread_info;
  thread_info = (PtrProcessesingBlock) lpParam;
  InfoBlock block_info;

  Py_ssize_t signal_count, thread_idx, record_size, in_size, cols, lines;

  record_size = thread_info->record_size;

  int result, end_of_frame=0;
  clock_t start, end;
  double t1=0, t2=0, t3=0, t4=0, t5=0, t6=0, t7=0;

  uint8_t *outptr, *inptr, *write;
  uint8_t *pUncomp=NULL, *pUncompTr=NULL, *read, *data_ptr;
  bool on_inptr0 = true;

  char * destination_cursor;
  char * source_cursor, *source_end ;
  size_t destination_written;
  size_t destination_write;
  size_t destination_size;
  size_t source_remain;
  size_t source_read;

  HANDLE hFile;
  HANDLE hMap;
  LPVOID lpBasePtr;
  LARGE_INTEGER liFileSize;

  hFile = CreateFileW(thread_info->file_name,
                      GENERIC_READ,                          // dwDesiredAccess
                      FILE_SHARE_READ,                       // dwShareMode
                      NULL,                                  // lpSecurityAttributes
                      OPEN_EXISTING,                         // dwCreationDisposition
                      FILE_FLAG_RANDOM_ACCESS,                 // dwFlagsAndAttributes
                      0);                                    // hTemplateFile
  if (hFile == INVALID_HANDLE_VALUE) {
    hFile = CreateFileW(thread_info->file_name,
                        GENERIC_READ,                          // dwDesiredAccess
                        FILE_SHARE_READ|FILE_SHARE_WRITE,                                     // dwShareMode
                        NULL,                                  // lpSecurityAttributes
                        OPEN_EXISTING,                         // dwCreationDisposition
                        FILE_FLAG_RANDOM_ACCESS,                 // dwFlagsAndAttributes
                        0);
    if (hFile == INVALID_HANDLE_VALUE) {
      fprintf(stderr, "CreateFile failed with error %d\n", GetLastError());
      snprintf(err_string, 1024, "CreateFile failed with error %d\n\0", GetLastError());
      PyErr_SetString(PyExc_OSError, err_string);
      THREAD_RETURN_NULL();
    }
  }

  if (!GetFileSizeEx(hFile, &liFileSize)) {
    fprintf(stderr, "GetFileSize failed with error %d\n", GetLastError());
    snprintf(err_string, 1024, "GetFileSize failed with error %d\n\0", GetLastError());
    PyErr_SetString(PyExc_OSError, err_string);
    CloseHandle(hFile);
    THREAD_RETURN_NULL();
  }

  if (liFileSize.QuadPart == 0) {
    fprintf(stderr, "File is empty\n");
    snprintf(err_string, 1024, "File is empty\n\0");
    PyErr_SetString(PyExc_OSError, err_string);
    CloseHandle(hFile);
    THREAD_RETURN_NULL();
  }

  hMap = CreateFileMapping(
           hFile,
           NULL,                          // Mapping attributes
           PAGE_READONLY,                 // Protection flags
           0,                             // MaximumSizeHigh
           0,                             // MaximumSizeLow
           NULL);                         // Name
  if (hMap == 0) {
    fprintf(stderr, "CreateFileMapping failed with error %d\n", GetLastError());
    snprintf(err_string, 1024, "CreateFileMapping failed with error %d\n\0", GetLastError());
    PyErr_SetString(PyExc_OSError, err_string);
    CloseHandle(hFile);
    THREAD_RETURN_NULL();
  }

  lpBasePtr = MapViewOfFile(
                hMap,
                FILE_MAP_READ,         // dwDesiredAccess
                0,                     // dwFileOffsetHigh
                0,                     // dwFileOffsetLow
                0);                    // dwNumberOfBytesToMap
  if (lpBasePtr == NULL) {
    fprintf(stderr, "MapViewOfFile failed with error %d\n", GetLastError());
    snprintf(err_string, 1024, "MapViewOfFile failed with error %d\n\0", GetLastError());
    PyErr_SetString(PyExc_OSError, err_string);
    CloseHandle(hMap);
    CloseHandle(hFile);
    THREAD_RETURN_NULL();
  }

  thread_info->block_ready_0 =  CreateEvent(
                                  NULL,               // default security attributes
                                  true,               // manual-reset event
                                  false,              // initial state is nonsignaled
                                  NULL                // object name
                                );
  thread_info->block_ready_1 =  CreateEvent(
                                  NULL,               // default security attributes
                                  true,               // manual-reset event
                                  false,              // initial state is nonsignaled
                                  NULL                // object name
                                );
  thread_info->bytes_ready_0 =  CreateEvent(
                                  NULL,               // default security attributes
                                  true,               // manual-reset event
                                  false,              // initial state is nonsignaled
                                  NULL                // object name
                                );
  thread_info->bytes_ready_1 =  CreateEvent(
                                  NULL,               // default security attributes
                                  true,               // manual-reset event
                                  false,              // initial state is nonsignaled
                                  NULL                // object name
                                );

  HANDLE  *hthread=NULL;

  hthread = CreateThread(
              NULL,
              0,
              get_channel_raw_bytes_complete_decompress_thread,
              lpParam,
              0,
              NULL
            );

  if (!hthread) {
    PyErr_SetString(PyExc_ValueError, "Failed to create decompress thread\n\0");
    THREAD_RETURN_NULL();
  }

  SetEvent(thread_info->block_ready_0);
  SetEvent(thread_info->block_ready_1);

  for (int block_idx=thread_info->idx; block_idx<thread_info->block_count; block_idx+=thread_info->thread_count) {
    block_info = thread_info->block_info[block_idx];

    if (on_inptr0) {
      WaitForSingleObject(thread_info->block_ready_0, INFINITE);
      memcpy(thread_info->inptr0, ((uint8_t*)lpBasePtr) + block_info.address, block_info.compressed_size);
      on_inptr0 = false;
      ResetEvent(thread_info->block_ready_0);
      SetEvent(thread_info->bytes_ready_0);
    }
    else {
      WaitForSingleObject(thread_info->block_ready_1, INFINITE);
      memcpy(thread_info->inptr1, ((uint8_t*)lpBasePtr) + block_info.address, block_info.compressed_size);
      on_inptr0 = true;
      ResetEvent(thread_info->block_ready_1);
      SetEvent(thread_info->bytes_ready_1);
    }

  }

  WaitForSingleObject(hthread, INFINITE);

  CloseHandle(hthread);
  CloseHandle(thread_info->block_ready_0);
  CloseHandle(thread_info->block_ready_1);
  CloseHandle(thread_info->bytes_ready_0);
  CloseHandle(thread_info->bytes_ready_1);
  UnmapViewOfFile(lpBasePtr);
  CloseHandle(hMap);
  CloseHandle(hFile);

  //printf("IDX=%d t1=%lf t2=%lf t3=%lf t4=%lf t5=%lf t6=%lf t7=%lf\n", thread_info->idx, t1, t2, t3, t4, t5, t6, t7);
  THREAD_RETURN_NULL();
}

#else
void * get_channel_raw_bytes_complete_C(void *lpParam )
{
  Py_ssize_t count, byte_count, byte_offset, delta, thread_count, param, block_type;
  int64_t original_size, compressed_size, record_offset, block_limit, cycles, current_uncompressed_size=0, current_out_size=0, max_cycles=0;
  PtrProcessesingBlock thread_info;
  thread_info = (PtrProcessesingBlock) lpParam;
  InfoBlock block_info;

  Py_ssize_t signal_count, thread_idx, record_size, in_size, cols, lines;

  record_size = thread_info->record_size;

  int result, end_of_frame=0;
  clock_t start, end;
  double t1=0, t2=0, t3=0, t4=0, t5=0, t6=0, t7=0;

  uint8_t *outptr, *inptr, *write;
  uint8_t *pUncomp=NULL, *pUncompTr=NULL, *read, *data_ptr;
  bool on_inptr0 = true;

  char * destination_cursor;
  char * source_cursor, *source_end ;
  size_t destination_written;
  size_t destination_write;
  size_t destination_size;
  size_t source_remain;
  size_t source_read;

  int fdin = open(thread_info->file_name, O_RDONLY);
  struct stat statbuf;
  uint8_t * lpBasePtr;

  fstat (fdin, &statbuf);

  lpBasePtr = mmap (0, statbuf.st_size, PROT_READ, MAP_SHARED, fdin, 0);

  pthread_t dwthread;

  pthread_cond_init(&thread_info->block_ready_0, NULL) ;
  pthread_cond_init(&thread_info->block_ready_1, NULL) ;
  pthread_cond_init(&thread_info->bytes_ready_0, NULL) ;
  pthread_cond_init(&thread_info->bytes_ready_1, NULL) ;

  pthread_mutex_init(&thread_info->bytes_ready_lock_0, NULL) ;
  pthread_mutex_init(&thread_info->bytes_ready_lock_1, NULL) ;
  pthread_mutex_init(&thread_info->block_ready_lock_0, NULL) ;
  pthread_mutex_init(&thread_info->block_ready_lock_1, NULL) ;

  thread_info->bytes_really_ready_0 = false;
  thread_info->bytes_really_ready_1 = false;
  thread_info->block_really_ready_0 = true;
  thread_info->block_really_ready_1 = true;

  if (pthread_create(&dwthread, NULL, get_channel_raw_bytes_complete_decompress_thread, lpParam))
  {
    PyErr_SetString(PyExc_ValueError, "Failed to create processing thread\n\0");
    THREAD_RETURN_NULL();
  }

  for (int block_idx=thread_info->idx; block_idx<thread_info->block_count; block_idx+=thread_info->thread_count) {
    block_info = thread_info->block_info[block_idx];

    if (on_inptr0) {

      pthread_mutex_lock(&thread_info->block_ready_lock_0);
      while (!thread_info->block_really_ready_0)
        pthread_cond_wait(&thread_info->block_ready_0, &thread_info->block_ready_lock_0);
      thread_info->block_really_ready_0 = false;
      pthread_mutex_unlock(&thread_info->block_ready_lock_0);

      memcpy(thread_info->inptr0, ((uint8_t*)lpBasePtr) + block_info.address, block_info.compressed_size);
      on_inptr0 = false;

      pthread_mutex_lock(&thread_info->bytes_ready_lock_0);
      thread_info->bytes_really_ready_0 = true;
      pthread_cond_signal(&thread_info->bytes_ready_0);
      pthread_mutex_unlock(&thread_info->bytes_ready_lock_0);
    }
    else {
      pthread_mutex_lock(&thread_info->block_ready_lock_1);
      while (!thread_info->block_really_ready_1)
        pthread_cond_wait(&thread_info->block_ready_1, &thread_info->block_ready_lock_1);
      thread_info->block_really_ready_1 = false;
      pthread_mutex_unlock(&thread_info->block_ready_lock_1);

      memcpy(thread_info->inptr1, ((uint8_t*)lpBasePtr) + block_info.address, block_info.compressed_size);
      on_inptr0 = true;

      pthread_mutex_lock(&thread_info->bytes_ready_lock_1);
      thread_info->bytes_really_ready_1 = true;
      pthread_cond_signal(&thread_info->bytes_ready_1);
      pthread_mutex_unlock(&thread_info->bytes_ready_lock_1);
    }

  }

  pthread_join(dwthread, NULL);
  munmap(lpBasePtr, statbuf.st_size);
  close(fdin);

  //printf("IDX=%d t1=%lf t2=%lf t3=%lf t4=%lf t5=%lf t6=%lf t7=%lf\n", thread_info->idx, t1, t2, t3, t4, t5, t6, t7);
  THREAD_RETURN_NULL();
}
#endif


static PyObject *get_channel_raw_bytes_complete(PyObject *self, PyObject *args)
{
  Py_ssize_t info_count, signal_count, signal_and_invalidation_count, thread_count=11;
  PyObject *data_blocks_info, *signals, *out = NULL, *item, *ref, *obj, *group_index, *InvalidationArray, *file_name;

  char *outptr;
  char *read_pos = NULL, *write_pos = NULL;
  Py_ssize_t position = 0, record_size = 0,
             cycles, step = 0, invalidation_bytes;
  Py_ssize_t isize = 0, offset = 0, out_size;
  int is_list;
  int64_t byte_offset, byte_count, new_cycles, max_compressed=0, record_offset=0;
  int64_t invalidation_bit_position;

  PtrInfoBlock block_info;
  InfoBlock info_block;
  PtrProcessesingBlock thread_info;
  PtrProcessesingBlock thread;

  FILE *fptr;
  uint8_t *buffer;
  int result;
  clock_t start, end;
  double tt=0;

  if (!PyArg_ParseTuple(args, "OOOnnnO|n",
                        &data_blocks_info, &signals, &file_name, &cycles, &record_size, &invalidation_bytes, &group_index,
                        &thread_count))
  {
    return NULL;
  }
  else
  {
    // the invalidation bytes are the last bytes of each record, and their output holds all cycles
    if (invalidation_bytes < 0 || invalidation_bytes > record_size ||
        (invalidation_bytes && cycles > PY_SSIZE_T_MAX / invalidation_bytes)) {
      PyErr_Format(PyExc_ValueError, "%zd invalidation bytes do not fit %zd cycles of %zd byte records",
                   invalidation_bytes, cycles, record_size);
      return NULL;
    }
    ref = PyImport_ImportModule("asammdf");
    InvalidationArray = PyObject_GetAttrString(ref, "InvalidationArray");
    Py_XDECREF(ref);
    //fptr = fopen(file_name,"rb");

    PtrSignalInfo signal_info;

    is_list = PyList_Check(signals);
    if (is_list) {
      signal_count = PyList_Size(signals);
    }
    else {
      signal_count = PyTuple_Size(signals);
    }

    if (invalidation_bytes) {
      signal_and_invalidation_count = signal_count +1;
      signal_info = (PtrSignalInfo) malloc(sizeof(SignalInfo) * (signal_count + 1));
      if (!signal_info) {
        PyErr_SetString(PyExc_ValueError, "Memmory allocation error for signal_info\n\0");
        return NULL;
      }
    }
    else {
      signal_and_invalidation_count = signal_count;
      signal_info = (PtrSignalInfo) malloc(sizeof(SignalInfo) * signal_count);
      if (!signal_info) {
        PyErr_SetString(PyExc_ValueError, "Memmory allocation error for signal_info\n\0");
        return NULL;
      }
    }
    for (int i=0; i<signal_count; i++) {
      if (is_list) {
        obj = PyList_GetItem(signals, i);
      }
      else {
        obj = PyTuple_GetItem(signals, i);
      }

      if (PyList_Check(obj)) {
        byte_offset = PyLong_AsLongLong(PyList_GetItem(obj, 0));
        byte_count = PyLong_AsLongLong(PyList_GetItem(obj, 1));
        invalidation_bit_position = PyLong_AsLongLong(PyList_GetItem(obj, 2));
      }
      else {
        byte_offset = PyLong_AsLongLong(PyTuple_GetItem(obj, 0));
        byte_count = PyLong_AsLongLong(PyTuple_GetItem(obj, 1));
        invalidation_bit_position = PyLong_AsLongLong(PyTuple_GetItem(obj, 2));
      }

      // a negative position means no invalidation bit, the others index the invalidation bytes and the cache
      if (!PyErr_Occurred() && invalidation_bytes && invalidation_bit_position / 8 >= invalidation_bytes) {
        PyErr_Format(PyExc_ValueError, "invalidation bit position %lld is outside the %zd invalidation bytes",
                     (long long) invalidation_bit_position, invalidation_bytes);
      }
      // each output holds all cycles of the channel
      if (!PyErr_Occurred() && byte_count && cycles > PY_SSIZE_T_MAX / byte_count) {
        PyErr_Format(PyExc_ValueError, "%zd cycles of %lld bytes do not fit in memory",
                     cycles, (long long) byte_count);
      }
      if (PyErr_Occurred()) {
        for (int j=0; j<i; j++) Py_DECREF(signal_info[j].obj);
        free(signal_info);
        Py_XDECREF(InvalidationArray);
        return NULL;
      }

      obj = PyByteArray_FromStringAndSize(NULL, byte_count * cycles);
      if (!obj) return NULL;

      signal_info[i].byte_offset = byte_offset;
      signal_info[i].byte_count = byte_count;
      signal_info[i].invalidation_bit_position = invalidation_bit_position;
      signal_info[i].data = (uint8_t *) PyByteArray_AsString(obj);
      signal_info[i].obj = obj;

    }

    if (invalidation_bytes) {
      obj = PyByteArray_FromStringAndSize(NULL, invalidation_bytes * cycles);
      if (!obj) return NULL;
      signal_info[signal_count].byte_offset = record_size - invalidation_bytes;
      signal_info[signal_count].byte_count = invalidation_bytes;
      signal_info[signal_count].invalidation_bit_position = -1;
      signal_info[signal_count].data = (uint8_t *) PyByteArray_AsString(obj);
      signal_info[signal_count].obj = obj;
    }

    is_list = PyList_Check(data_blocks_info);
    if (is_list) {
      info_count = PyList_Size(data_blocks_info);
    }
    else {
      info_count = PyTuple_Size(data_blocks_info);
    }

    if (info_count)
    {
      if (info_count < thread_count) {
        thread_count = info_count;
      }

#if defined(_WIN32)

      HANDLE  *hThreads=NULL;
      DWORD   *dwThreadIdArray=NULL;
      hThreads = (HANDLE  *) malloc(sizeof(HANDLE) * thread_count);
      dwThreadIdArray = (DWORD  *) malloc(sizeof(DWORD) * thread_count);
#else

      pthread_t *dwThreadIdArray = (pthread_t  *) malloc(sizeof(pthread_t) * thread_count);

#endif

      block_info = (PtrInfoBlock) malloc(sizeof(InfoBlock) * info_count);
      if (!block_info) {
        PyErr_SetString(PyExc_ValueError, "Memmory allocation error for block_info\n\0");
        return NULL;
      }
      thread_info = (PtrProcessesingBlock) malloc(sizeof(ProcessesingBlock) * thread_count);
      if (!thread_info) {
        PyErr_SetString(PyExc_ValueError, "Memmory allocation error for thread_info\n\0");
        return NULL;
      }

      record_offset =0;

      for (int i=0; i<info_count; i++) {

        block_info[i].idx = (Py_ssize_t) i;
        block_info[i].count = (Py_ssize_t) info_count;
        if (is_list) {
          item = PyList_GetItem(data_blocks_info, i);
        }
        else {
          item = PyTuple_GetItem(data_blocks_info, i);
        }

        ref = PyObject_GetAttrString(
                item,
                "address");

        block_info[i].address = (int64_t) PyLong_AsLongLong(ref);
        Py_XDECREF(ref);

        ref = PyObject_GetAttrString(
                item,
                "original_size");

        block_info[i].original_size = (int64_t) PyLong_AsLongLong(ref);
        Py_XDECREF(ref);

        ref = PyObject_GetAttrString(
                item,
                "compressed_size");

        block_info[i].compressed_size = (int64_t) PyLong_AsLongLong(ref);
        Py_XDECREF(ref);

        ref = PyObject_GetAttrString(
                item,
                "block_type");

        block_info[i].block_type = PyLong_AsSsize_t(ref);
        Py_XDECREF(ref);

        ref = PyObject_GetAttrString(
                item,
                "param");

        block_info[i].param = PyLong_AsSsize_t(ref);
        Py_XDECREF(ref);
        ref = PyObject_GetAttrString(
                item,
                "block_limit");

        if (ref == Py_None) {
          block_info[i].block_limit = -1;
        }
        else {
          block_info[i].block_limit = PyLong_AsLongLong(ref);
        }
        Py_XDECREF(ref);

        block_info[i].record_offset = record_offset;

        record_offset += block_info[i].original_size / record_size;

        max_compressed = MAX(max_compressed, block_info[i].compressed_size);
      }

      // printf("MAX compressed=%ld\n", max_compressed);

      for (int i=0; i<thread_count; i++) {

        thread_info[i].block_info = block_info;
        thread_info[i].block_count = info_count;
        thread_info[i].signals = signal_info;
        thread_info[i].signal_count = signal_and_invalidation_count;
        thread_info[i].record_size = record_size;
        thread_info[i].idx = i;
        thread_info[i].thread_count = thread_count;
#if defined(_WIN32)
        thread_info[i].file_name = PyUnicode_AsWideCharString(file_name, &out_size);
#else
        thread_info[i].file_name = PyUnicode_AsUTF8AndSize(file_name, &out_size);
#endif
        thread_info[i].inptr0 = malloc(max_compressed);
        thread_info[i].inptr1 = malloc(max_compressed);
      }

      //printf("%d threads %d blocks %d cycles %d size\n", thread_count, info_count, cycles, cycles * byte_count);

#if defined(_WIN32)
      for (int i=0; i< thread_count; i++) {
        hThreads[i] = CreateThread(
                        NULL,
                        0,
                        get_channel_raw_bytes_complete_C,
                        &thread_info[i],
                        0,
                        NULL
                      );
        if (!hThreads[i]) {
          PyErr_SetString(PyExc_ValueError, "Failed to create processing thread\n\0");
          return NULL;
        }
      }

      for (int i=0; i< thread_count; i++) {
        WaitForSingleObject(hThreads[i], INFINITE);
        CloseHandle(hThreads[i]);
        if (thread_info[i].file_name) PyMem_Free(thread_info[i].file_name);
      }

#else
      for (int i=0; i< thread_count; i++) {
        if (pthread_create(&(dwThreadIdArray[i]), NULL, get_channel_raw_bytes_complete_C, &thread_info[i]))
        {
          PyErr_SetString(PyExc_ValueError, "Failed to create processing thread\n\0");
          return NULL;
        }
      }

      for (int i=0; i< thread_count; i++) {
        pthread_join(dwThreadIdArray[i], NULL);
      }

#endif
      for (int i=0; i< thread_count; i++) {
        if (thread_info[i].inptr0) free(thread_info[i].inptr0);
        if (thread_info[i].inptr1) free(thread_info[i].inptr1);
      }

      free(block_info);
      free(thread_info);
      free(dwThreadIdArray);
#if defined(_WIN32)
      free(hThreads);
#endif
    }

    PyObject *inv, *inv_array, *origin;

    out = PyTuple_New(signal_count);
    if (!out) {
      printf("erorare PyTuple_New(signal_count)\n");
      return NULL;
    }

    uint8_t * invalidation_data = NULL;
    if (invalidation_bytes) {
      invalidation_data = signal_info[signal_count].data;
    }

    PyObject **cache = malloc(sizeof(PyObject *) * invalidation_bytes * 8);
    if (!cache) {
      PyErr_SetString(PyExc_ValueError, "Failed to allocate memory for cache\n\0");
      return NULL;
    }
    for (int i=0; i< invalidation_bytes * 8; i++) cache[i] = NULL;

    for (int i=0; i<signal_count; i++) {
      //printf("signal %d\n", i);
      ref = PyTuple_New(2);
      if (!ref) {
        printf("erorare PyTuple_New(2)\n");
        return NULL;
      }
      PyTuple_SetItem(ref, 0, signal_info[i].obj);
      if (invalidation_data) {
        if (signal_info[i].invalidation_bit_position < 0) {
          Py_INCREF(Py_None);
          PyTuple_SetItem(ref, 1, Py_None);
        }
        else {

          if (!cache[signal_info[i].invalidation_bit_position]) {
            inv = get_invalidation_bits_array_C(invalidation_data, cycles, signal_info[i].invalidation_bit_position, invalidation_bytes);

            if (!inv) return NULL;
            origin = PyTuple_New(2);
            if (!origin) return NULL;
            Py_INCREF(group_index);
            PyTuple_SetItem(origin, 0, group_index);
            PyTuple_SetItem(origin, 1, PyLong_FromLongLong(signal_info[i].invalidation_bit_position));
            if (inv != Py_None) {
              inv_array = PyObject_CallFunction(
                            InvalidationArray,
                            "OO",
                            inv, origin);
              if (!inv_array) return NULL;
            }
            else {
              Py_INCREF(Py_None);
              inv_array = Py_None;
            }
            Py_XDECREF(inv);
            cache[signal_info[i].invalidation_bit_position] = inv_array;
            Py_XDECREF(origin);
          }

          Py_INCREF(cache[signal_info[i].invalidation_bit_position]);
          PyTuple_SetItem(ref, 1, cache[signal_info[i].invalidation_bit_position]);
        }
      }
      else {
        Py_INCREF(Py_None);
        PyTuple_SetItem(ref, 1, Py_None);
      }
      PyTuple_SetItem(out, i, ref);
    }

    for (int i=0; i< invalidation_bytes * 8; i++) {
      if (cache[i]) {
        Py_XDECREF(cache[i]);
        cache[i] = NULL;
      }
    }
    free(cache);

    // The output tuples took the signal buffers, the invalidation buffer is still ours.
    if (invalidation_bytes) {
      Py_XDECREF(signal_info[signal_count].obj);
    }
    free(signal_info);

    Py_XDECREF(InvalidationArray);

    return out;
  }
}


static PyObject *strip_text(PyObject *self, PyObject *args)
{
  Py_ssize_t i = 0;
  Py_ssize_t count, end=-1;
  PyObject *text, *out;
  uint8_t *ptr, *text_ptr;

  if (!PyArg_ParseTuple(args, "O", &text))
  {
    return NULL;
  }
  else
  {

    if (PyBytes_Check(text)) {
      count = PyBytes_Size(text);
      text_ptr = (uint8_t *) PyBytes_AsString(text);
    }
    else {
      count = PyByteArray_Size(text);
      text_ptr = (uint8_t *) PyByteArray_AsString(text);
    }
  
    for (i = 0, ptr = text_ptr; i < count; i++, ptr++)
    {
      if (*ptr <= 32) {
        if (!*ptr) {
          break;
        }
      }
      else {
        end = i;
      }
    }

    out = PyBytes_FromStringAndSize((char *) text_ptr, end + 1);
    return out;
  }
}


// Our Module's Function Definition struct
// We require this `NULL` to signal the end of our method
// definition
static PyMethodDef myMethods[] = {
  {"extract", extract, METH_VARARGS, "extract VLSD samples from raw block"},
  {"lengths", lengths, METH_VARARGS, "lengths"},
  {"get_vlsd_offsets", get_vlsd_offsets, METH_VARARGS, "get_vlsd_offsets"},
  {"get_vlsd_max_sample_size", get_vlsd_max_sample_size, METH_VARARGS, "get_vlsd_max_sample_size"},
  {"sort_data_block", sort_data_block, METH_VARARGS, "sort raw data group block"},
  {"positions", positions, METH_VARARGS, "positions"},
  {"get_channel_raw_bytes", get_channel_raw_bytes, METH_VARARGS, "get_channel_raw_bytes"},
  {"get_invalidation_bits_array", get_invalidation_bits_array, METH_VARARGS, "get_invalidation_bits_array"},
  {"data_block_from_arrays", data_block_from_arrays, METH_VARARGS, "data_block_from_arrays"},
  {"get_idx_with_edges", get_idx_with_edges, METH_VARARGS, "get_idx_with_edges"},
  {"reverse_transposition", reverse_transposition, METH_VARARGS, "reverse_transposition"},
  {"bytes_dtype_size", bytes_dtype_size, METH_VARARGS, "bytes_dtype_size"},
  {"get_channel_raw_bytes_parallel", get_channel_raw_bytes_parallel, METH_VARARGS, "get_channel_raw_bytes_parallel"},
  {"get_channel_raw_bytes_complete", get_channel_raw_bytes_complete, METH_VARARGS, "get_channel_raw_bytes_complete"},
  {"strip_text", strip_text, METH_VARARGS, "strip_text"},
  {NULL, NULL, 0, NULL}
};


static PyObject *cutils_exec(PyObject *module)
{
    import_array();
    return 0;
}

static PyModuleDef_Slot cutils_slots[] = {
    {Py_mod_exec, cutils_exec},
    {0, NULL}
};

// Our Module Definition struct
static struct PyModuleDef cutils = {
  .m_base = PyModuleDef_HEAD_INIT,
  .m_name ="cutils",
  .m_doc ="helper functions written in C for speed",
  .m_slots = cutils_slots,
  .m_methods = myMethods,
};

PyMODINIT_FUNC PyInit_cutils(void) {
    return PyModuleDef_Init(&cutils);
}

