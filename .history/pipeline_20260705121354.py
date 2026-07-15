import sys

print("====================================")
print("🚀 SUCCESS! Your Python environment is working.")
print(f"🐍 Python Version: {sys.version.split()[0]}")
print("====================================")

try:
    import cv2
    print("✅ OpenCV is installed and ready for video processing!")
except ImportError:
    print("❌ OpenCV is not installed yet (We will install this next!)")