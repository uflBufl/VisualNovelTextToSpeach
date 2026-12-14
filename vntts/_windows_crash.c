/* The shared Windows CRT calls us synchronously on the aborting thread.
 * No Python, GIL, symbol engine, heap buffers or stdio on the fault path. */
#define PY_SSIZE_T_CLEAN
#define PSAPI_VERSION 2
#include <Python.h>
#include <windows.h>
#include <psapi.h>
#include <io.h>
#include <signal.h>

#define FRAME_LIMIT 64
#define NAME_LIMIT 64

static HANDLE log_handle;
static void (__cdecl *python_abort)(int);

static char *hex32(char *out, DWORD value)
{
    for (int shift = 28; shift >= 0; shift -= 4)
        *out++ = "0123456789abcdef"[(value >> shift) & 15];
    return out;
}

/* Query the mapped image, including modules loaded since startup. Never write
 * absolute addresses, paths, or a filename from a truncated path buffer. */
static char *frame(char *out, void *pc)
{
    MEMORY_BASIC_INFORMATION region;
    WCHAR path[1024];
    *out++ = ' ';
    if (!VirtualQuery(pc, &region, sizeof(region)) || region.Type != MEM_IMAGE) {
        *out++ = '?';
        return out;
    }
    DWORD size = GetMappedFileNameW(GetCurrentProcess(), pc, path, ARRAYSIZE(path));
    DWORD start = size;
    if (size && size < ARRAYSIZE(path)) {
        while (start && path[start - 1] != L'\\' && path[start - 1] != L'/')
            --start;
    }
    if (start == size || size - start > NAME_LIMIT) {
        *out++ = '?';
    } else {
        for (DWORD i = start; i < size; ++i) {
            WCHAR c = path[i];
            *out++ = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_')
                     ? (char)c : '_';
        }
    }
    *out++ = '+';
    return hex32(out, (DWORD)((uintptr_t)pc - (uintptr_t)region.AllocationBase));
}

static void record_abort(void)
{
    /* SIGABRT is one-shot. Keep the bounded record off the faulting stack. */
    static char record[64 + FRAME_LIMIT * (1 + NAME_LIMIT + 1 + 8)] =
        "\nVNTTS-ABORT-1 ";
    char *out = record + sizeof("\nVNTTS-ABORT-1 ") - 1;
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    out = hex32(out, now.dwHighDateTime);
    out = hex32(out, now.dwLowDateTime);
    void *stack[FRAME_LIMIT + 1];
    USHORT count = CaptureStackBackTrace(1, ARRAYSIZE(stack), stack, NULL);
    for (USHORT i = 0; i < count && i < FRAME_LIMIT; ++i)
        out = frame(out, stack[i]);
    if (count > FRAME_LIMIT)
        *out++ = '!';
    *out++ = '\n';

    /* O_APPEND is implemented by the CRT, not by the underlying HANDLE. */
    OVERLAPPED end = {0};
    end.Offset = end.OffsetHigh = MAXDWORD;
    DWORD written;
    WriteFile(log_handle, record, (DWORD)(out - record), &written, &end);
}

static void __cdecl on_abort(int signum)
{
    __try {
        record_abort();
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        /* Even a damaged stack must not bypass the Python crash reporter. */
    }
    /* UCRT already reset SIGABRT. CPython restores its predecessor and raises
     * the signal again after dumping Python frames to the same descriptor. */
    if (python_abort != NULL)
        python_abort(signum);
}

static PyObject *install(PyObject *self, PyObject *args)
{
    int fd;
    if (!PyArg_ParseTuple(args, "i:install", &fd))
        return NULL;
    if (python_abort != NULL)
        Py_RETURN_NONE;
    log_handle = (HANDLE)_get_osfhandle(fd);
    if (log_handle == INVALID_HANDLE_VALUE)
        return PyErr_SetFromErrno(PyExc_OSError);

    void (__cdecl *previous)(int) = signal(SIGABRT, on_abort);
    if (previous == SIG_ERR)
        return PyErr_SetFromErrno(PyExc_OSError);
    if (previous == SIG_DFL || previous == SIG_IGN) {
        signal(SIGABRT, previous);
        PyErr_SetString(PyExc_RuntimeError, "No Python abort handler installed");
        return NULL;
    }
    python_abort = previous;
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"install", install, METH_VARARGS, "Chain the active faulthandler SIGABRT handler."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_windows_crash", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__windows_crash(void)
{
    return PyModule_Create(&module);
}
