#!/usr/bin/env bash
# Builds opencv-simd.js, the OpenCV that the phone camera page tracks with: version 4.12.0 with only the functions in
# functions.py, for processors that work on several numbers at once. It gives the same answers as the published
# OpenCV.js in about 60% of the time. Only needed to change that file; the page uses the packed copy beside this script.
#
#   sudo apt-get install emscripten cmake ninja-build     (built with emscripten 3.1.6)
#   tools/phone_opencv/build.sh /tmp/opencv-build
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=${1:?folder to build in}
url=https://files.pythonhosted.org/packages/ac/71/25c98e634b6bdeca4727c7f6d6927b056080668c5008ad3c8fc9e7f8f6ec/opencv-python-4.12.0.88.tar.gz
sum=8b738389cede219405f6f3880b851efa3415ccd674752219377353f017d2994d
mkdir -p "$work/build"; cd "$work"
[ -f source.tar.gz ] || curl -fsSL -o source.tar.gz "$url"
echo "$sum  source.tar.gz" | sha256sum -c -
[ -d source ] || { mkdir source; tar xzf source.tar.gz -C source --strip-components=1 opencv-python-4.12.0.88/opencv; }
flags="-s WASM=1 -s SINGLE_FILE=1 -s USE_PTHREADS=0 -msimd128 -s EXPORTED_FUNCTIONS=\"['_malloc', '_free']\""
off=(); for name in ADE CUDA EIGEN FFMPEG GSTREAMER GTK IPP AVIF JASPER JPEG WEBP OPENEXR OPENJPEG OPENGL OPENVX OPENNI OPENNI2 PNG TBB TIFF V4L \
  OPENCL GPHOTO2 LAPACK ITT QUIRC PTHREADS_PF PROTOBUF FLATBUFFERS; do off+=("-DWITH_$name=OFF"); done
for name in apps dnn photo gapi ml imgcodecs objdetect shape videoio videostab highgui superres stitching java python2 python3; do off+=("-DBUILD_opencv_$name=OFF"); done
cd build
export OPENCV_JS_WHITELIST="$here/functions.py"
cmake -G Ninja "${off[@]}" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_opencv_js=ON -DBUILD_ZLIB=ON -DENABLE_PIC=FALSE \
  -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_DOCS=OFF -DBUILD_PACKAGE=OFF -DCV_TRACE=OFF \
  -DCV_ENABLE_INTRINSICS=ON -DCPU_BASELINE= -DCPU_DISPATCH= -DPYTHON_DEFAULT_EXECUTABLE="$(command -v python3)" \
  "-DCMAKE_C_FLAGS=$flags" "-DCMAKE_CXX_FLAGS=$flags" "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" \
  -DCMAKE_TOOLCHAIN_FILE="$(dirname "$(readlink -f "$(command -v emcc)")")/cmake/Modules/Platform/Emscripten.cmake" "$work/source/opencv"
ninja opencv.js
# As the published file does, hand out the library itself and not a promise of it.
python3 - "$here/opencv-simd.js.gz" <<'PY'
import gzip, hashlib, sys
code = open('bin/opencv.js').read()
assert code.count('  return cv.ready\n') == 1
code = code.replace('  return cv.ready\n', '  return cv\n').encode()
with open(sys.argv[1], 'wb') as out:
    out.write(gzip.compress(code, 9, mtime=0))
print(len(code), hashlib.sha256(code).hexdigest())
PY
