"""
Record the audio of a single app (e.g. only Brave) on Windows 10 2004+ / 11.

Uses the WASAPI "process loopback" API: you give it a process id and it
records only what that process tree plays (or everything EXCEPT that tree).
Audio is delivered as 16 kHz mono float32 numpy arrays, ready for Whisper.
"""

import ctypes
import threading
from ctypes import POINTER, Structure, byref, c_longlong, c_uint32, c_uint64, c_void_p, wintypes

import comtypes
import numpy as np
from comtypes import COMMETHOD, COMObject, GUID, HRESULT, IUnknown

SR = 16000

# ---- Win32 / COM definitions -------------------------------------------------

AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_STREAMFLAGS_EVENTCALLBACK = 0x00040000
AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2
VT_BLOB = 65
ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
LOOPBACK_INCLUDE_TREE = 0
LOOPBACK_EXCLUDE_TREE = 1


class WAVEFORMATEX(Structure):
    _pack_ = 1
    _fields_ = [("wFormatTag", wintypes.WORD), ("nChannels", wintypes.WORD),
                ("nSamplesPerSec", wintypes.DWORD), ("nAvgBytesPerSec", wintypes.DWORD),
                ("nBlockAlign", wintypes.WORD), ("wBitsPerSample", wintypes.WORD),
                ("cbSize", wintypes.WORD)]


class ACTIVATION_PARAMS(Structure):
    _fields_ = [("ActivationType", ctypes.c_int),
                ("TargetProcessId", wintypes.DWORD),
                ("ProcessLoopbackMode", ctypes.c_int)]


class BLOB(Structure):
    _fields_ = [("cbSize", ctypes.c_ulong), ("pBlobData", c_void_p)]


class PROPVARIANT(Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort),
                ("r3", ctypes.c_ushort), ("blob", BLOB)]


class IAudioCaptureClient(IUnknown):
    _iid_ = GUID("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetBuffer",
                  (["out"], POINTER(c_void_p), "ppData"),
                  (["out"], POINTER(c_uint32), "pNumFramesToRead"),
                  (["out"], POINTER(wintypes.DWORD), "pdwFlags"),
                  (["out"], POINTER(c_uint64), "pu64DevicePosition"),
                  (["out"], POINTER(c_uint64), "pu64QPCPosition")),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint32, "NumFramesRead")),
        COMMETHOD([], HRESULT, "GetNextPacketSize", (["out"], POINTER(c_uint32), "pNumFrames")),
    ]


class IAudioClient(IUnknown):
    _iid_ = GUID("{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Initialize",
                  (["in"], ctypes.c_int, "ShareMode"),
                  (["in"], wintypes.DWORD, "StreamFlags"),
                  (["in"], c_longlong, "hnsBufferDuration"),
                  (["in"], c_longlong, "hnsPeriodicity"),
                  (["in"], POINTER(WAVEFORMATEX), "pFormat"),
                  (["in"], POINTER(GUID), "AudioSessionGuid")),
        COMMETHOD([], HRESULT, "GetBufferSize", (["out"], POINTER(c_uint32), "p")),
        COMMETHOD([], HRESULT, "GetStreamLatency", (["out"], POINTER(c_longlong), "p")),
        COMMETHOD([], HRESULT, "GetCurrentPadding", (["out"], POINTER(c_uint32), "p")),
        COMMETHOD([], HRESULT, "IsFormatSupported",
                  (["in"], ctypes.c_int, "ShareMode"),
                  (["in"], POINTER(WAVEFORMATEX), "pFormat"),
                  (["out"], POINTER(POINTER(WAVEFORMATEX)), "ppClosest")),
        COMMETHOD([], HRESULT, "GetMixFormat", (["out"], POINTER(POINTER(WAVEFORMATEX)), "pp")),
        COMMETHOD([], HRESULT, "GetDevicePeriod",
                  (["out"], POINTER(c_longlong), "a"), (["out"], POINTER(c_longlong), "b")),
        COMMETHOD([], HRESULT, "Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "SetEventHandle", (["in"], wintypes.HANDLE, "eventHandle")),
        COMMETHOD([], HRESULT, "GetService",
                  (["in"], POINTER(GUID), "riid"),
                  (["out"], POINTER(POINTER(IUnknown)), "ppv")),
    ]


class IActivateAudioInterfaceAsyncOperation(IUnknown):
    _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetActivateResult",
                  (["out"], POINTER(ctypes.c_long), "activateResult"),
                  (["out"], POINTER(POINTER(IUnknown)), "activatedInterface")),
    ]


class IActivateAudioInterfaceCompletionHandler(IUnknown):
    _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
    _methods_ = [
        COMMETHOD([], HRESULT, "ActivateCompleted",
                  (["in"], POINTER(IActivateAudioInterfaceAsyncOperation), "op")),
    ]


class IAgileObject(IUnknown):
    _iid_ = GUID("{94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90}")
    _methods_ = []


class _CompletionHandler(COMObject):
    _com_interfaces_ = [IActivateAudioInterfaceCompletionHandler, IAgileObject]

    def __init__(self):
        super().__init__()
        self.done = threading.Event()

    def ActivateCompleted(self, this, op):
        self.done.set()
        return 0


_mmdev = ctypes.WinDLL("Mmdevapi.dll")
_ActivateAsync = _mmdev.ActivateAudioInterfaceAsync
_ActivateAsync.argtypes = [wintypes.LPCWSTR, POINTER(GUID), POINTER(PROPVARIANT),
                           POINTER(IActivateAudioInterfaceCompletionHandler),
                           POINTER(POINTER(IActivateAudioInterfaceAsyncOperation))]
_ActivateAsync.restype = HRESULT

_k32 = ctypes.WinDLL("kernel32")
_k32.CreateEventW.restype = wintypes.HANDLE
_k32.CreateEventW.argtypes = [c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
_k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]


def _activate_process_loopback(pid: int, include: bool) -> "IAudioClient":
    params = ACTIVATION_PARAMS(ACTIVATION_TYPE_PROCESS_LOOPBACK, pid,
                               LOOPBACK_INCLUDE_TREE if include else LOOPBACK_EXCLUDE_TREE)
    pv = PROPVARIANT()
    pv.vt = VT_BLOB
    pv.blob.cbSize = ctypes.sizeof(params)
    pv.blob.pBlobData = ctypes.cast(byref(params), c_void_p)

    handler = _CompletionHandler()
    op = POINTER(IActivateAudioInterfaceAsyncOperation)()
    _ActivateAsync("VAD\\Process_Loopback", byref(IAudioClient._iid_), byref(pv),
                   handler.QueryInterface(IActivateAudioInterfaceCompletionHandler), byref(op))
    if not handler.done.wait(5):
        raise RuntimeError("Timed out activating app audio capture")
    hr, unk = op.GetActivateResult()
    if hr < 0:
        raise OSError(f"Could not capture that app's audio (HRESULT 0x{hr & 0xFFFFFFFF:08X})")
    return unk.QueryInterface(IAudioClient)


# ---- public API -------------------------------------------------------------

class AppAudioCapture:
    """
    Captures audio from a process tree.
      include=True  -> only that app (e.g. Brave's main process pid)
      include=False -> everything on the PC except that app (use own pid = "all audio")
    on_audio(np.ndarray float32, 16 kHz mono) is called from a background thread.
    """

    def __init__(self, pid: int, on_audio, include: bool = True, on_error=None):
        self.pid, self.on_audio, self.include, self.on_error = pid, on_audio, include, on_error
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self):
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        evt = None
        try:
            client = _activate_process_loopback(self.pid, self.include)
            flags = (AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
                     AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY)
            # Ask Windows to deliver 16 kHz mono 16-bit directly (it converts for us).
            fmt = WAVEFORMATEX(1, 1, SR, SR * 2, 2, 16, 0)
            client.Initialize(0, flags, 2_000_000, 0, byref(fmt), None)

            evt = _k32.CreateEventW(None, False, False, None)
            client.SetEventHandle(evt)
            cap = client.GetService(byref(IAudioCaptureClient._iid_)).QueryInterface(IAudioCaptureClient)
            client.Start()

            while not self._stop.is_set():
                _k32.WaitForSingleObject(evt, 200)
                while cap.GetNextPacketSize() > 0:
                    data, frames, bflags, _, _ = cap.GetBuffer()
                    if frames:
                        if bflags & AUDCLNT_BUFFERFLAGS_SILENT or not data:
                            pcm = np.zeros(frames, np.float32)
                        else:
                            raw = ctypes.string_at(data, frames * 2)
                            pcm = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
                        self.on_audio(pcm)
                    cap.ReleaseBuffer(frames)
            client.Stop()
        except Exception as e:
            if self.on_error:
                self.on_error(e)
            else:
                raise
        finally:
            if evt:
                _k32.CloseHandle(evt)
