#!/usr/bin/env bash
# Build XFOIL 6.99 (Drela, MIT; GPL) from source into third_party/Xfoil/bin/xfoil.
# Needs the conda env from environment.yml plus: conda install -c conda-forge gfortran xorg-libx11 xorg-xorgproto make
# Plotting is never used (XFOIL is driven in batch mode), but the code links against libX11.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV="${CONDA_PREFIX:?activate the airfoil-cfm conda env first}"
export PATH="$ENV/bin:$PATH"

mkdir -p third_party && cd third_party
[ -f xfoil6.99.tgz ] || curl -sSfL -o xfoil6.99.tgz https://web.mit.edu/drela/Public/web/xfoil/xfoil6.99.tgz
[ -d Xfoil ] || tar xzf xfoil6.99.tgz

# Old Fortran 77 code: modern gfortran needs legacy mode and relaxed argument checks.
LEGACY="-std=legacy -fallow-argument-mismatch -fno-automatic"

# 1) plot library, double precision
cd Xfoil/plotlib
cp config.make.gfortranDP config.make
make FC=gfortran CC=clang \
     FFLAGS="-O2 -fdefault-real-8 $LEGACY" \
     CFLAGS="-O2 -DUNDERSCORE -I$ENV/include"

# 2) xfoil itself
cd ../bin
make -f Makefile_gfortran xfoil FC=gfortran CC=clang \
     FFLAGS="-O2 -fdefault-real-8 $LEGACY" FFLOPT="-O2 -fdefault-real-8 $LEGACY" \
     CFLAGS="-O2 -DUNDERSCORE" \
     PLTLIB="-L$ENV/lib -lX11 -Wl,-rpath,$ENV/lib" INSTALLCMD=true
echo "built: $(pwd)/xfoil"
