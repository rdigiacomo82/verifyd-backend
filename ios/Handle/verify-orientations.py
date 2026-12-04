"""Validate multitasking support in the processed application bundle."""
import plistlib
import sys
from pathlib import Path

required = {
    "UIInterfaceOrientationPortrait",
    "UIInterfaceOrientationPortraitUpsideDown",
    "UIInterfaceOrientationLandscapeLeft",
    "UIInterfaceOrientationLandscapeRight",
}
with Path(sys.argv[1]).open("rb") as stream:
    info = plistlib.load(stream)
key = "UISupportedInterfaceOrientations"
for setting in (key, key + "~ipad"):
    values = info.get(setting, info.get(key))
    if not isinstance(values, list) or not required.issubset(values):
        sys.exit(f"Invalid {setting} in {sys.argv[1]}: expected all four orientations.")
print("Verified all four iPad orientations in the app bundle.")
