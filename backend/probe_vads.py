"""Probe silero-vad 6.3 + fireredvad 0.0.2 APIs for the VAD A/B harness."""
import importlib.metadata as md
import inspect
import pkgutil

for pkg in ("onnxruntime", "silero-vad", "fireredvad"):
    try:
        print(f"{pkg} == {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg} == MISSING")

print("\n=== silero_vad top-level ===")
import silero_vad
print([n for n in dir(silero_vad) if not n.startswith("_")])
try:
    from silero_vad import utils_vad
    print("utils_vad names:", [n for n in dir(utils_vad) if not n.startswith("_")])
    print("get_speech_timestamps sig:", inspect.signature(utils_vad.get_speech_timestamps))
except Exception as e:
    print("utils_vad import err:", repr(e))
try:
    from silero_vad import VadOptions
    print("VadOptions fields:", [f for f in VadOptions.__dataclass_fields__] if hasattr(VadOptions, "__dataclass_fields__") else dir(VadOptions))
except Exception as e:
    print("VadOptions err:", repr(e))
try:
    from silero_vad.model import SileroVAD
    print("SileroVAD init:", inspect.signature(SileroVAD.__init__))
except Exception as e:
    print("SileroVAD err:", repr(e))

print("\n=== fireredvad top-level ===")
import fireredvad
print([n for n in dir(fireredvad) if not n.startswith("_")])
print("submodules:", [m.name for m in pkgutil.iter_modules(fireredvad.__path__)])
for modname in [m.name for m in pkgutil.iter_modules(fireredvad.__path__)]:
    try:
        mod = __import__(f"fireredvad.{modname}", fromlist=["*"])
        names = [n for n in dir(mod) if not n.startswith("_") and n[0].isupper() or n.startswith(("load", "infer", "detect", "process"))]
        if names:
            print(f"  fireredvad.{modname}:", names[:20])
    except Exception as e:
        print(f"  {modname} import err:", repr(e))