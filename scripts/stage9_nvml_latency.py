import ctypes, time
lib = ctypes.CDLL("libnvidia-ml.so.1")
lib.nvmlInit_v2()
h = ctypes.c_void_p(); lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
t0 = time.monotonic()
for _ in range(20):
    v = ctypes.c_uint(); lib.nvmlDeviceGetPcieThroughput(h, 0, ctypes.byref(v))
print("ms_per_call", (time.monotonic() - t0) / 20 * 1000)
