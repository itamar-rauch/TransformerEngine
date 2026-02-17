# UBLib Design Document

**Date:** 2026-02-09
**Status:** Draft
**Purpose:** Extract userbuffers from TransformerEngine into a standalone library

---

## Executive Summary

**What:** Extract userbuffers from TE into standalone library called `ublib`

**Why:** Make it reusable for multiple projects, cleaner architecture, independent versioning

**How:** Build ublib as a shared library (`libublib.so`) that TE links against

**Key Decision:** Use **CMake FetchContent** so TE developers need zero setup
- John clones TE, runs `pip install -e .` → CMake auto-downloads ublib
- No manual installation required!
- First build downloads ublib (~2 min), subsequent builds use cache (fast)

**For Production:** Install ublib via system package manager or PyPI

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture Options](#architecture-options)
3. [Recommended Architecture](#recommended-architecture)
4. [How Option 1 Works: Build, Install, and Usage Flow](#how-option-1-works-build-install-and-usage-flow)
   - [Developer Workflow: Making It Seamless](#developer-workflow-making-it-seamless)
5. [API Design](#api-design)
6. [Integration with TransformerEngine](#integration-with-transformerengine)
7. [Distribution Options](#distribution-options)
8. [Migration Path](#migration-path)
9. [Open Questions](#open-questions)

---

## Quick Reference for Presentation

### The Problem We're Solving
Current state: Userbuffers code is embedded in TE, can't be reused by other projects.

### The Solution
Extract to standalone library `ublib` that:
- ✅ Multiple projects can use
- ✅ Has clean C++ and Python APIs
- ✅ TE links against via CMake
- ✅ **Zero friction for developers** (auto-downloads via CMake)

### How TE Developers Use It

**Development (John's workflow):**
```bash
git clone https://github.com/NVIDIA/transformer_engine.git
cd transformer_engine
pip install -e .  # ← CMake auto-downloads ublib, just works!
```

**Production:**
```bash
pip install ublib  # Pre-built package
pip install transformer_engine  # Finds ublib automatically
```

### Where Ublib Lives After Installation

```
/usr/local/lib/libublib.so       ← Compiled library
/usr/local/include/ublib/        ← C++ headers
/usr/local/lib/cmake/Ublib/      ← CMake config
```

### How TE Finds and Uses It

```cmake
# In TE's CMakeLists.txt
find_package(Ublib 1.0 REQUIRED)  # ← Searches /usr/local
target_link_libraries(transformer_engine PUBLIC Ublib::ublib)
```

At runtime: OS loads `libublib.so` when Python imports TE (automatic via RPATH)

---

## Overview

### Current State

Userbuffers code currently lives in TransformerEngine at:
```
transformer_engine/common/comm_gemm_overlap/userbuffers/
├── ipcsocket.cc
├── ipcsocket.h
├── userbuffers-host.cpp
├── userbuffers.cu
└── userbuffers.h
```

**Key Features:**
- GPU-GPU communication primitives (AllGather, ReduceScatter, P2P)
- Overlap communication with GEMM compute
- Support for FP8, BF16, FP16 datatypes
- Atomic and pipelined variants
- Optional MPI support (compile-time flag: `NVTE_UB_WITH_MPI`)
- Multi-node NVLink (MNNVL) with CUDA multicast support

### Goals

1. **Extract** userbuffers into standalone library (`ublib`)
2. **Make it reusable** for multiple projects beyond TE
3. **Maintain MPI support** as optional feature
4. **Provide clean APIs** for both C++ and Python consumers
5. **Enable seamless TE integration** with minimal changes

---

## Architecture Options

### Option 1: Standalone C++ Shared Library + Python Package ✅ RECOMMENDED

```
ublib/                              # Repository root
├── CMakeLists.txt                  # Main build configuration
├── UblibConfig.cmake.in            # For CMake find_package()
├── pyproject.toml                  # Python packaging (PEP 517)
├── setup.py                        # Python build glue
│
├── include/ublib/                  # Public C++ headers
│   ├── ublib.h                     # Main API
│   ├── communicator.h              # Communicator class
│   ├── types.h                     # Enums, structs
│   └── version.h                   # Version macros
│
├── src/                            # Implementation
│   ├── core/
│   │   ├── userbuffers.cu          # CUDA kernels
│   │   ├── userbuffers-host.cpp    # Host-side setup
│   │   └── ipcsocket.cc            # IPC sockets
│   └── python/
│       └── bindings.cpp            # pybind11 bindings
│
├── python/ublib/                   # Pure Python layer
│   ├── __init__.py
│   ├── communicator.py             # Pythonic wrapper
│   └── utils.py
│
├── tests/
│   ├── cpp/                        # C++ unit tests
│   └── python/                     # pytest tests
│
├── examples/
│   ├── cpp/
│   │   └── simple_allgather.cpp
│   └── python/
│       └── simple_allgather.py
│
└── docs/
    ├── api/
    │   ├── cpp_api.md
    │   └── python_api.md
    └── integration_guide.md
```

**What Gets Built:**
1. `libublib.so` (or `.dylib`/`.dll`) - Shared C++ library
2. `_ublib_cpp.so` - Python extension module (wraps libublib.so)
3. Python package `ublib` - Pure Python + extension

**Distribution:**
- **C++ users:** Install via CMake, pkg-config, or manual linking
- **Python users:** `pip install ublib`

**Pros:**
- ✅ Clean separation from TE
- ✅ Standard build/distribution mechanisms
- ✅ Single source of truth
- ✅ Independent versioning and releases
- ✅ Both C++ and Python consumers supported
- ✅ Shared library means single compiled artifact

**Cons:**
- ⚠️ More infrastructure (CI, packaging, docs)
- ⚠️ Requires coordination between C++ and Python releases

---

### Option 2: Git Submodule / CMake FetchContent

```
transformer_engine/
├── 3rdparty/
│   └── ublib/                      # Git submodule
└── CMakeLists.txt                  # add_subdirectory(3rdparty/ublib)
```

**Integration:**
```cmake
# In TE's CMakeLists.txt
add_subdirectory(3rdparty/ublib)
target_link_libraries(transformer_engine PRIVATE ublib)
```

**Pros:**
- ✅ Simple to set up
- ✅ Source always available
- ✅ No separate distribution needed

**Cons:**
- ❌ Tightly coupled to TE repo
- ❌ Other projects need separate integration
- ❌ No independent versioning
- ❌ Harder for Python-only users

---

### Option 3: Python-First Package

Treat ublib as primarily a Python package with C++ extension.

**Pros:**
- ✅ Easy for Python users

**Cons:**
- ❌ C++ consumers must depend on Python package (awkward)
- ❌ Not suitable for C++-first projects like TE

---

## Recommended Architecture

**Go with Option 1** - Standalone C++ library with Python bindings.

### Why?

1. **Multiple consumers**: TE and "several uses" mentioned by user
2. **Flexibility**: Both C++ and Python APIs
3. **Independence**: Can evolve separately from TE
4. **Industry standard**: Familiar pattern (like NCCL, cuBLAS, etc.)

---

## How Option 1 Works: Build, Install, and Usage Flow

This section explains the complete lifecycle of ublib from compilation to usage in TE.

### Step-by-Step Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│ STEP 1: Build ublib                                                  │
│ Developer/CI runs: cmake && make                                     │
└────────────────┬────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│ STEP 2: Install ublib                                                │
│ Developer/CI runs: make install                                      │
│ Files are copied to install location                                 │
└────────────────┬────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│ STEP 3: TE finds ublib                                               │
│ TE's CMake runs: find_package(Ublib)                                 │
│ CMake searches for ublib in standard locations                       │
└────────────────┬────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│ STEP 4: TE links to ublib                                            │
│ TE's binary gets linked to libublib.so                               │
└────────────────┬────────────────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│ STEP 5: Runtime                                                      │
│ When TE runs, OS loads libublib.so from library path                 │
└─────────────────────────────────────────────────────────────────────┘
```

---

### Detailed Breakdown

#### STEP 1: Building ublib

**What happens:**
CMake compiles the C++ and CUDA source files into a shared library.

**Commands:**
```bash
cd ublib
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local  # or ~/.local, or /opt/ublib
make -j$(nproc)
```

**What CMake does:**
1. Configures build based on `CMakeLists.txt`
2. Detects CUDA compiler (nvcc)
3. Compiles:
   - `src/core/userbuffers.cu` → `userbuffers.o`
   - `src/core/userbuffers-host.cpp` → `userbuffers-host.o`
   - `src/core/ipcsocket.cc` → `ipcsocket.o`
4. Links all `.o` files together into `libublib.so` (or `.dylib` on Mac, `.dll` on Windows)

**Output in build directory:**
```
ublib/build/
├── libublib.so              # THE SHARED LIBRARY
├── libublib.so.1            # Symlink with version
├── libublib.so.1.0.0        # Actual versioned library
├── CMakeFiles/              # Build artifacts
└── src/
    └── core/
        ├── userbuffers.o
        ├── userbuffers-host.o
        └── ipcsocket.o
```

**Key point:** At this stage, `libublib.so` exists only in the build directory. It's not yet "installed" anywhere.

---

#### STEP 2: Installing ublib

**What happens:**
The compiled library and headers are copied to a system location where other projects can find them.

**Command:**
```bash
make install
# or with sudo if installing to /usr/local
sudo make install
```

**What gets installed and where:**

**Scenario A: Install to `/usr/local`** (default, system-wide):
```
/usr/local/
├── lib/
│   ├── libublib.so -> libublib.so.1.0.0    # Symlink
│   ├── libublib.so.1 -> libublib.so.1.0.0  # Symlink with major version
│   ├── libublib.so.1.0.0                   # Actual library
│   └── cmake/
│       └── Ublib/
│           ├── UblibConfig.cmake           # Tells CMake how to use ublib
│           ├── UblibConfigVersion.cmake    # Version info
│           └── UblibTargets.cmake          # Link targets
└── include/
    └── ublib/
        ├── ublib.h                          # Public headers
        ├── communicator.h
        ├── types.h
        └── version.h
```

**Scenario B: Install to custom location** (e.g., home directory):
```bash
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/.local
make install
```

Results in:
```
$HOME/.local/
├── lib/
│   ├── libublib.so
│   └── cmake/Ublib/...
└── include/
    └── ublib/...
```

**Scenario C: Install to conda environment:**
```bash
cmake .. -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX
make install
```

Results in:
```
$CONDA_PREFIX/
├── lib/
│   ├── libublib.so
│   └── cmake/Ublib/...
└── include/
    └── ublib/...
```

**Key files installed:**

1. **`libublib.so`** - The actual compiled code (shared library)
2. **Headers** (`ublib/*.h`) - API definitions for C++ code to include
3. **CMake config files** (`cmake/Ublib/*.cmake`) - Tell CMake how to find and link ublib

---

#### STEP 3: TE finds ublib via CMake

**What happens:**
When building TE, CMake searches for installed ublib.

**In TE's `CMakeLists.txt`:**
```cmake
find_package(Ublib 1.0 REQUIRED)
```

**How `find_package()` works:**

CMake searches for `UblibConfig.cmake` in these locations (in order):
1. `$CMAKE_PREFIX_PATH/lib/cmake/Ublib/`
2. `/usr/local/lib/cmake/Ublib/`
3. `/usr/lib/cmake/Ublib/`
4. `$Ublib_DIR/` (if set by user)

**Example search on Linux:**
```
Searching for UblibConfig.cmake:
  ✗ /usr/lib/cmake/Ublib/UblibConfig.cmake (not found)
  ✓ /usr/local/lib/cmake/Ublib/UblibConfig.cmake (FOUND!)
```

**What happens when found:**

`UblibConfig.cmake` contains:
```cmake
# This file was generated by CMake during ublib installation

# Tell CMake where ublib headers are
set(Ublib_INCLUDE_DIRS "/usr/local/include")

# Tell CMake where the library file is
set(Ublib_LIBRARIES "/usr/local/lib/libublib.so")

# Create an "imported target" that TE can link against
add_library(Ublib::ublib SHARED IMPORTED)
set_target_properties(Ublib::ublib PROPERTIES
    IMPORTED_LOCATION "/usr/local/lib/libublib.so"
    INTERFACE_INCLUDE_DIRECTORIES "/usr/local/include"
)
```

**Result:** CMake now knows:
- ✅ Where ublib headers are: `/usr/local/include/ublib/`
- ✅ Where the library is: `/usr/local/lib/libublib.so`
- ✅ How to link to it: Use target `Ublib::ublib`

---

#### STEP 4: TE links to ublib

**What happens:**
TE's build system creates binaries that reference ublib.

**In TE's `CMakeLists.txt`:**
```cmake
# Create TE's library
add_library(transformer_engine SHARED
    transformer_engine/common/comm_gemm_overlap/comm_gemm_overlap.cpp
    # ... other sources
)

# Link TE to ublib
target_link_libraries(transformer_engine
    PUBLIC Ublib::ublib
)
```

**What CMake does:**

1. **Compilation:** When compiling `comm_gemm_overlap.cpp`:
   ```bash
   nvcc -c comm_gemm_overlap.cpp \
        -I/usr/local/include \  # Ublib headers automatically included!
        -o comm_gemm_overlap.o
   ```

2. **Linking:** When creating `libtransformer_engine.so`:
   ```bash
   nvcc -shared \
        comm_gemm_overlap.o \
        other_files.o \
        -L/usr/local/lib \           # Look for libraries here
        -lublib \                     # Link to libublib.so
        -o libtransformer_engine.so
   ```

3. **Embedding runtime path (RPATH):**
   CMake automatically adds RPATH so the OS knows where to find `libublib.so` at runtime:
   ```bash
   # Embedded in libtransformer_engine.so:
   RPATH: /usr/local/lib
   NEEDED: libublib.so
   ```

**Result:** `libtransformer_engine.so` now has a dependency on `libublib.so`

You can verify this:
```bash
ldd libtransformer_engine.so
# Output:
#   libublib.so.1 => /usr/local/lib/libublib.so.1
#   libcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12
#   ...
```

---

#### STEP 5: Runtime - Loading the library

**What happens:**
When a Python script imports TE, the OS loads all required shared libraries.

**Python script:**
```python
import transformer_engine  # Triggers loading of TE C++ extension
```

**OS dynamic linker does:**
```
1. Load transformer_engine.so (TE's Python extension)
2. Check dependencies: needs libublib.so
3. Search for libublib.so in:
   - RPATH embedded in the binary (/usr/local/lib)
   - LD_LIBRARY_PATH environment variable
   - System paths (/lib, /usr/lib, /usr/local/lib)
4. Found! Load libublib.so into memory
5. Resolve symbols (function addresses)
6. Continue loading other dependencies...
```

**If ublib is NOT found:**
```
ImportError: libublib.so.1: cannot open shared object file: No such file or directory
```

**How to fix if not found:**

**Option 1:** Set `LD_LIBRARY_PATH` (Linux/Mac):
```bash
export LD_LIBRARY_PATH=/path/to/ublib/lib:$LD_LIBRARY_PATH
python my_script.py
```

**Option 2:** Install ublib to a standard location (preferred):
```bash
# Already in /usr/local/lib, which is standard
# No environment variables needed!
```

**Option 3:** Use RPATH during TE build (already done by CMake):
CMake automatically embeds the path, so this usually "just works".

---

### Visual Summary: Where Everything Lives

**After ublib installation:**
```
Filesystem:
├── /usr/local/lib/
│   └── libublib.so  ◄──────────┐
│                                │
├── /usr/local/include/          │
│   └── ublib/                   │
│       └── ublib.h              │
│                                │
└── /home/user/                  │
    └── transformer_engine/      │
        ├── build/               │
        │   └── libtransformer_engine.so ──── depends on ────┘
        │                        │
        └── python/              │
            └── transformer_engine/
                └── __init__.py ─── imports ─── libtransformer_engine.so
```

**When Python script runs:**
```
Python process:
├── Python interpreter
├── transformer_engine module (Python)
│   └── libtransformer_engine.so (C++ extension)
│       └── libublib.so ◄──── Loaded from /usr/local/lib
│           ├── userbuffers.cu code (CUDA kernels)
│           └── userbuffers-host.cpp code
└── Other modules...
```

---

### Concrete Example: End-to-End

**Scenario:** TE developer wants to build TE with ublib

**Step 1: Install ublib (one-time setup)**
```bash
# Clone ublib
git clone https://github.com/NVIDIA/ublib.git
cd ublib

# Build and install
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local
make -j8
sudo make install

# Verify installation
ls /usr/local/lib/libublib.so        # ✓ Library is there
ls /usr/local/include/ublib/ublib.h  # ✓ Headers are there
```

**Step 2: Build TE**
```bash
cd ~/transformer_engine

# Clean build
rm -rf build
mkdir build && cd build

# CMake will automatically find ublib in /usr/local
cmake ..
# Output:
#   -- Found Ublib: /usr/local/lib/libublib.so (found version "1.0.0")

make -j8
```

**Step 3: Install TE Python package**
```bash
cd ~/transformer_engine
pip install -e .
```

**Step 4: Use it!**
```bash
python
>>> import transformer_engine
>>> # Works! TE loaded libublib.so from /usr/local/lib
```

---

### Alternative: Using Custom Install Location

**If you don't have sudo or prefer home directory:**

**Step 1: Install ublib to home directory**
```bash
cd ublib/build
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/.local
make install

# Now ublib is in:
# $HOME/.local/lib/libublib.so
# $HOME/.local/include/ublib/
```

**Step 2: Tell TE where to find ublib**

**Option A:** Set environment variable before building TE:
```bash
export CMAKE_PREFIX_PATH=$HOME/.local:$CMAKE_PREFIX_PATH
cd transformer_engine/build
cmake ..  # Now finds ublib in $HOME/.local
make
```

**Option B:** Tell CMake explicitly:
```bash
cd transformer_engine/build
cmake .. -DUblib_DIR=$HOME/.local/lib/cmake/Ublib
make
```

**Step 3: Tell runtime where to find libublib.so**
```bash
export LD_LIBRARY_PATH=$HOME/.local/lib:$LD_LIBRARY_PATH
python
>>> import transformer_engine  # Works!
```

**Or (better):** Have CMake embed the path (RPATH) automatically:
```cmake
# In TE's CMakeLists.txt (already done)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
```

Then you don't need `LD_LIBRARY_PATH` at all!

---

### For CI/CD Environments

**Example: GitHub Actions / Jenkins**

```yaml
# .github/workflows/build.yml
steps:
  - name: Install ublib
    run: |
      git clone https://github.com/NVIDIA/ublib.git
      cd ublib
      mkdir build && cd build
      cmake .. -DCMAKE_INSTALL_PREFIX=$GITHUB_WORKSPACE/install
      make install

  - name: Build TransformerEngine
    run: |
      export CMAKE_PREFIX_PATH=$GITHUB_WORKSPACE/install:$CMAKE_PREFIX_PATH
      cd transformer_engine
      mkdir build && cd build
      cmake ..
      make

  - name: Test
    run: |
      export LD_LIBRARY_PATH=$GITHUB_WORKSPACE/install/lib:$LD_LIBRARY_PATH
      python -m pytest tests/
```

**Alternative: Cache ublib installation**
```yaml
  - name: Cache ublib
    uses: actions/cache@v3
    with:
      path: ~/ublib-install
      key: ublib-${{ hashFiles('ublib/CMakeLists.txt') }}

  - name: Install ublib (if not cached)
    if: steps.cache.outputs.cache-hit != 'true'
    run: |
      # build and install to ~/ublib-install
```

---

### Summary: Key Locations

| What | Where (default) | Configured by |
|------|----------------|---------------|
| **ublib source code** | `~/ublib/` | `git clone` |
| **ublib build artifacts** | `~/ublib/build/` | `mkdir build` |
| **Installed `libublib.so`** | `/usr/local/lib/libublib.so` | `CMAKE_INSTALL_PREFIX` |
| **Installed headers** | `/usr/local/include/ublib/` | `CMAKE_INSTALL_PREFIX` |
| **CMake config** | `/usr/local/lib/cmake/Ublib/` | Auto-generated |
| **TE finds ublib via** | `find_package(Ublib)` | Searches standard paths |
| **TE links to ublib** | `target_link_libraries()` | In TE's CMakeLists.txt |
| **Runtime loads from** | `/usr/local/lib/` (via RPATH) | Embedded in binary |

---

### Developer Workflow: Making It Seamless

**The Problem:**
If John from the TE team wants to work on a feature, does he need to manually install ublib first?

**YES, by default** - but we can make it automatic! Here are the solutions:

---

#### Solution 1: CMake FetchContent (Automatic Download) ✅ RECOMMENDED FOR DEVELOPMENT

**What it does:**
CMake automatically downloads, builds, and uses ublib during TE's build - no manual installation needed!

**In TE's `CMakeLists.txt`:**
```cmake
# Try to find ublib on system first
find_package(Ublib 1.0 QUIET)

if(NOT Ublib_FOUND)
    # Not found? Download and build it automatically!
    message(STATUS "Ublib not found, downloading from GitHub...")

    include(FetchContent)
    FetchContent_Declare(
        ublib
        GIT_REPOSITORY https://github.com/NVIDIA/ublib.git
        GIT_TAG        v1.0.0  # Or main, or specific commit
    )
    FetchContent_MakeAvailable(ublib)
endif()

# Now ublib is available either way!
target_link_libraries(transformer_engine PUBLIC Ublib::ublib)
```

**John's workflow:**
```bash
cd transformer_engine
pip install -e .
# That's it! CMake handles ublib automatically
```

**Behind the scenes (first time only):**
```
-- Ublib not found, downloading from GitHub...
-- Downloading ublib...
-- Building ublib...
-- Ublib ready!
-- Building TransformerEngine...
```

**Subsequent builds are fast** - ublib is cached in `build/_deps/`.

**Pros:**
- ✅ **Zero setup** for new developers
- ✅ Works on any machine
- ✅ Exact version control (pinned to git tag)
- ✅ Clean: Ublib lives in TE's `build/` directory, doesn't pollute system

**Cons:**
- ⚠️ First build is slower (downloads and compiles ublib)
- ⚠️ Each TE clone has its own ublib copy (disk space)

**Best for:** Development environments, CI/CD

---

#### Solution 2: System-Wide Install (One-Time Setup)

**What it does:**
Ublib is installed once system-wide, all projects share it.

**Setup (one-time per machine):**
```bash
# System administrator or developer runs once:
git clone https://github.com/NVIDIA/ublib.git
cd ublib && mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local
sudo make install
```

**John's workflow:**
```bash
cd transformer_engine
pip install -e .
# Works! CMake finds ublib in /usr/local
```

**Pros:**
- ✅ Fast TE builds (ublib already compiled)
- ✅ Single ublib installation shared by all projects
- ✅ Standard system library practice

**Cons:**
- ⚠️ Requires sudo for /usr/local
- ⚠️ Manual version management
- ⚠️ One-time setup required per machine

**Best for:** Production deployments, HPC clusters

---

#### Solution 3: Bootstrap Script

**What it does:**
Provide a setup script that handles dependencies automatically.

**In TE repo: `scripts/setup_dev.sh`:**
```bash
#!/bin/bash
# Setup development environment for TransformerEngine

set -e

INSTALL_DIR=${1:-$HOME/.local}

echo "Setting up TransformerEngine development environment..."
echo "Installing ublib to $INSTALL_DIR"

# Check if ublib is already installed
if [ ! -f "$INSTALL_DIR/lib/libublib.so" ]; then
    echo "Installing ublib..."
    git clone https://github.com/NVIDIA/ublib.git /tmp/ublib
    cd /tmp/ublib
    mkdir build && cd build
    cmake .. -DCMAKE_INSTALL_PREFIX=$INSTALL_DIR
    make -j$(nproc)
    make install
    cd -
    rm -rf /tmp/ublib
    echo "✓ Ublib installed to $INSTALL_DIR"
else
    echo "✓ Ublib already installed"
fi

# Set environment
export CMAKE_PREFIX_PATH=$INSTALL_DIR:$CMAKE_PREFIX_PATH
export LD_LIBRARY_PATH=$INSTALL_DIR/lib:$LD_LIBRARY_PATH

echo ""
echo "Setup complete! Now you can build TE:"
echo "  pip install -e ."
echo ""
echo "Add these to your ~/.bashrc:"
echo "  export CMAKE_PREFIX_PATH=$INSTALL_DIR:\$CMAKE_PREFIX_PATH"
echo "  export LD_LIBRARY_PATH=$INSTALL_DIR/lib:\$LD_LIBRARY_PATH"
```

**John's workflow:**
```bash
cd transformer_engine
./scripts/setup_dev.sh
# Installs ublib to ~/.local

pip install -e .
```

**Pros:**
- ✅ Automated setup
- ✅ No sudo required (installs to home directory)
- ✅ User-friendly for new contributors

**Cons:**
- ⚠️ Still needs one-time run
- ⚠️ Requires maintaining the script

**Best for:** Open-source contributors, new team members

---

#### Solution 4: Docker Dev Container

**What it does:**
Provide a Docker container with ublib pre-installed.

**In TE repo: `.devcontainer/Dockerfile`:**
```dockerfile
FROM nvidia/cuda:12.3-devel-ubuntu22.04

# Install ublib
RUN git clone https://github.com/NVIDIA/ublib.git /tmp/ublib && \
    cd /tmp/ublib && \
    mkdir build && cd build && \
    cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local && \
    make install && \
    rm -rf /tmp/ublib

# Install Python and other deps
RUN apt-get update && apt-get install -y python3-pip

WORKDIR /workspace
```

**`.devcontainer/devcontainer.json`:**
```json
{
    "name": "TransformerEngine Dev",
    "dockerFile": "Dockerfile",
    "mounts": [
        "source=${localWorkspaceFolder},target=/workspace,type=bind"
    ]
}
```

**John's workflow (VS Code):**
1. Open TE repo in VS Code
2. Click "Reopen in Container"
3. Done! Ublib is already installed

**Or via Docker:**
```bash
docker build -t te-dev .devcontainer/
docker run -it --gpus all -v $(pwd):/workspace te-dev
cd /workspace
pip install -e .
```

**Pros:**
- ✅ **Perfect environment reproducibility**
- ✅ Zero setup on any machine with Docker
- ✅ Isolates from host system

**Cons:**
- ⚠️ Requires Docker
- ⚠️ Container overhead

**Best for:** Teams using VS Code / Docker, consistent environments

---

#### Solution 5: Pre-built Ublib Package

**What it does:**
Publish ublib to PyPI or Conda, install like any Python package.

**If ublib is on PyPI:**
```bash
pip install ublib  # Installs libublib.so automatically
```

**In TE's `setup.py`:**
```python
install_requires=[
    'torch>=2.0',
    'ublib>=1.0.0',  # ← Automatically installs ublib!
]
```

**John's workflow:**
```bash
cd transformer_engine
pip install -e .
# Automatically installs ublib as a dependency!
```

**Pros:**
- ✅ **Seamless** - just like any Python package
- ✅ Version management via pip
- ✅ Works everywhere pip works

**Cons:**
- ⚠️ Need to publish wheels for multiple platforms (Linux, Windows)
- ⚠️ Need wheels for different CUDA versions
- ⚠️ Wheel size can be large

**Best for:** End users, production deployments

---

### Recommended Strategy for TE

**Combine multiple approaches:**

#### **For Active Development** → Use FetchContent
```cmake
# In TE's CMakeLists.txt
find_package(Ublib 1.0 QUIET)
if(NOT Ublib_FOUND)
    FetchContent_Declare(ublib ...)
    FetchContent_MakeAvailable(ublib)
endif()
```

**Result:** John clones TE and runs `pip install -e .` - **just works!**

---

#### **For CI/CD** → Cache pre-built ublib
```yaml
# .github/workflows/test.yml
- name: Cache ublib
  uses: actions/cache@v3
  with:
    path: ~/.local
    key: ublib-${{ hashFiles('3rdparty/ublib-version.txt') }}

- name: Install ublib (if not cached)
  run: |
    if [ ! -f ~/.local/lib/libublib.so ]; then
      # Install ublib to ~/.local
    fi
```

**Result:** CI builds are fast (ublib cached)

---

#### **For Production** → System install or Docker
```bash
# Production deployment
apt-get install libublib  # From apt repo
# OR
pip install ublib  # From PyPI
```

**Result:** Clean, versioned dependencies

---

### Comparison Table

| Approach | John's Effort | Build Speed | Best For |
|----------|--------------|-------------|----------|
| **FetchContent** | None (automatic) | Slow first time, fast after | Development ✅ |
| **System Install** | One-time setup | Fast always | Production |
| **Bootstrap Script** | Run once | Fast after setup | New contributors |
| **Docker Container** | Open in VS Code | Fast (pre-built) | Teams |
| **PyPI Package** | None (pip installs it) | Fast | End users ✅ |

---

### What We Recommend for TE

**Use a hybrid approach:**

1. **FetchContent as default** - So `pip install -e .` just works for developers
2. **Provide bootstrap script** - For advanced users who want system install
3. **Document both** - Let developers choose their workflow

**This means:**
- ✅ John can start working immediately - no manual steps
- ✅ CI builds use cached ublib - fast and reliable
- ✅ Advanced users can optimize their setup
- ✅ Production uses proper package management

---

### Example Implementation

**In TE's `CMakeLists.txt`:**
```cmake
# Option 1: Use system-installed ublib (if available)
find_package(Ublib 1.0 QUIET)

if(Ublib_FOUND)
    message(STATUS "Using system-installed Ublib: ${Ublib_DIR}")
else()
    # Option 2: Auto-download if not found
    message(STATUS "Ublib not found on system, using FetchContent")

    include(FetchContent)
    FetchContent_Declare(
        ublib
        GIT_REPOSITORY https://github.com/NVIDIA/ublib.git
        GIT_TAG        v1.0.0
    )

    # Only download if not already in cache
    FetchContent_GetProperties(ublib)
    if(NOT ublib_POPULATED)
        message(STATUS "Downloading ublib...")
        FetchContent_Populate(ublib)
        add_subdirectory(${ublib_SOURCE_DIR} ${ublib_BINARY_DIR})
    endif()
endif()

# Now use ublib (works either way)
target_link_libraries(transformer_engine PUBLIC Ublib::ublib)
```

**Result for John:**
```bash
# First time
git clone https://github.com/NVIDIA/transformer_engine.git
cd transformer_engine
pip install -e .
# Output: "Downloading ublib... Building ublib... Done!"

# Subsequent builds
pip install -e .
# Output: "Using cached ublib... Done!" (fast!)
```

**No manual steps required! 🎉**

---

### Common Issues and Solutions

**Issue 1:** TE can't find ublib during build
```
CMake Error: Could not find a package configuration file provided by "Ublib"
```

**Solution:**
```bash
# Tell CMake where ublib is installed
export CMAKE_PREFIX_PATH=/path/to/ublib/install:$CMAKE_PREFIX_PATH
# OR
cmake .. -DUblib_DIR=/path/to/ublib/install/lib/cmake/Ublib
```

---

**Issue 2:** TE can't load ublib at runtime
```
ImportError: libublib.so.1: cannot open shared object file
```

**Solution:**
```bash
# Add ublib library path to LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/path/to/ublib/install/lib:$LD_LIBRARY_PATH

# Or install ublib to a standard location (/usr/local/lib)
# Or ensure RPATH is set correctly in TE's build
```

---

**Issue 3:** Version mismatch
```
Found Ublib: 0.9.0 but required is 1.0.0
```

**Solution:**
```bash
# Update ublib
cd ublib
git pull
cd build
make install

# Rebuild TE
cd transformer_engine/build
rm -rf *
cmake ..
make
```

---



## API Design

### C++ API

#### Header Structure

**`include/ublib/ublib.h`** - Main entry point:
```cpp
#ifndef UBLIB_H_
#define UBLIB_H_

#include <ublib/communicator.h>
#include <ublib/types.h>
#include <ublib/version.h>

namespace ublib {

// Factory functions for communicator creation
Communicator create_communicator(
    int myrank,
    int numranks,
    int mylocal,
    int numlocal,
    int mynode,
    int numnodes,
    const CommunicatorOptions& options = {}
);

#ifdef UBLIB_WITH_MPI
Communicator create_communicator_mpi(
    const CommunicatorOptions& options = {}
);
#endif

} // namespace ublib

#endif // UBLIB_H_
```

**`include/ublib/types.h`** - Core types:
```cpp
#ifndef UBLIB_TYPES_H_
#define UBLIB_TYPES_H_

#include <cuda_runtime.h>
#include <functional>
#include <cstddef>
#include <cstdint>

namespace ublib {

// Communication operation types
enum class CommType {
    ALLGATHER,
    REDUCE_SCATTER,
    SEND_RECV,
    ALL_TO_ALL
};

// Data types supported
enum class DType {
    FP32,
    FP16,
    BF16,
    FP8_E5M2,
    FP8_E4M3
};

// External communication callbacks (for non-MPI bootstrapping)
using AllgatherCallback = std::function<void(void*, size_t, void*, size_t, void*)>;
using BarrierCallback = std::function<void(void*)>;

// Configuration options
struct CommunicatorOptions {
    bool use_multicast = true;      // Enable CUDA multicast if available
    bool use_mnnvl = true;           // Enable multi-node NVLink
    int num_comm_sm = 16;            // SMs for communication kernels
    int timeout_sec = 110;           // Timeout for operations

    // For non-MPI bootstrapping
    AllgatherCallback allgather_fn = nullptr;
    BarrierCallback barrier_fn = nullptr;
    void* comm_world = nullptr;
    void* comm_intra = nullptr;
};

// Buffer registration handle
using BufferHandle = int;

} // namespace ublib

#endif // UBLIB_TYPES_H_
```

**`include/ublib/communicator.h`** - Main communicator class:
```cpp
#ifndef UBLIB_COMMUNICATOR_H_
#define UBLIB_COMMUNICATOR_H_

#include <ublib/types.h>
#include <memory>
#include <vector>

namespace ublib {

class Communicator {
public:
    // No public constructor - use factory functions
    Communicator(const Communicator&) = delete;
    Communicator& operator=(const Communicator&) = delete;
    Communicator(Communicator&&) = default;
    Communicator& operator=(Communicator&&) = default;

    ~Communicator();

    // Buffer management
    BufferHandle register_buffer(
        void** buffer_ptr,
        size_t bytes,
        bool allocate = true
    );

    void* get_buffer_ptr(BufferHandle handle);
    size_t get_buffer_size(BufferHandle handle);

    // Communication operations
    void allgather(
        BufferHandle handle,
        size_t offset,
        size_t elements,
        cudaStream_t stream = nullptr,
        cudaEvent_t launch_event = nullptr
    );

    void reduce_scatter(
        BufferHandle handle,
        size_t offset,
        size_t elements,
        cudaStream_t stream = nullptr,
        cudaEvent_t launch_event = nullptr
    );

    // FP8 variants
    void reduce_scatter_fp8(
        void* output,
        float* scale,
        BufferHandle handle,
        size_t offset,
        size_t elements,
        DType fp8_type,
        cudaStream_t stream = nullptr
    );

    // Strided variants (for GEMM overlap)
    void reduce_scatter_strided(
        void* output,
        BufferHandle handle,
        size_t offset,
        size_t row_elements,
        size_t col_elements,
        size_t stride_elements,
        cudaStream_t stream = nullptr
    );

    void reduce_scatter_strided_atomic(
        void* output,
        BufferHandle handle,
        size_t offset,
        size_t row_elements,
        size_t col_elements,
        size_t stride_elements,
        int num_chunks,
        void* counters,
        cudaStream_t stream = nullptr
    );

    // P2P communication
    void send(
        BufferHandle src_handle,
        size_t src_offset,
        BufferHandle dst_handle,
        size_t dst_offset,
        size_t bytes,
        int peer,
        cudaStream_t stream = nullptr
    );

    void recv(
        BufferHandle src_handle,
        size_t src_offset,
        BufferHandle dst_handle,
        size_t dst_offset,
        size_t bytes,
        int peer,
        cudaStream_t stream = nullptr
    );

    void send_recv(
        BufferHandle src_handle,
        BufferHandle dst_handle,
        size_t send_offset,
        size_t recv_offset,
        size_t bytes,
        int send_peer,
        int recv_peer,
        cudaStream_t stream = nullptr
    );

    // Atomic synchronization utilities
    void producer(void* atomic_ptr, int chunk_id, cudaStream_t stream);
    void consumer(void* atomic_ptr, int chunk_id, cudaStream_t stream);
    void reset_counters(void* atomic_ptr, int num_chunks, bool allgather, cudaStream_t stream);

    // Communicator properties
    int rank() const;
    int size() const;
    int local_rank() const;
    int local_size() const;
    int node_rank() const;
    int num_nodes() const;

    bool supports_multicast() const;
    bool supports_mnnvl() const;

private:
    friend Communicator create_communicator(int, int, int, int, int, int, const CommunicatorOptions&);
#ifdef UBLIB_WITH_MPI
    friend Communicator create_communicator_mpi(const CommunicatorOptions&);
#endif

    // Private implementation (pimpl idiom for ABI stability)
    struct Impl;
    std::unique_ptr<Impl> impl_;

    explicit Communicator(std::unique_ptr<Impl> impl);
};

} // namespace ublib

#endif // UBLIB_COMMUNICATOR_H_
```

#### Example Usage (C++)

```cpp
#include <ublib/ublib.h>

int main() {
    // Create communicator (with MPI)
    #ifdef UBLIB_WITH_MPI
    auto comm = ublib::create_communicator_mpi();
    #else
    // Or with custom bootstrap callbacks
    ublib::CommunicatorOptions opts;
    opts.allgather_fn = my_allgather;
    opts.barrier_fn = my_barrier;
    auto comm = ublib::create_communicator(
        myrank, numranks, mylocal, numlocal, mynode, numnodes, opts
    );
    #endif

    // Register buffer (allocate)
    void* buffer_ptr = nullptr;
    auto handle = comm.register_buffer(&buffer_ptr, 1024 * 1024, /*allocate=*/true);

    // Use buffer for communication
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    comm.allgather(handle, /*offset=*/0, /*elements=*/512 * 1024, stream);

    cudaStreamSynchronize(stream);

    // Cleanup (RAII)
    return 0;
}
```

---

### Python API

**`python/ublib/__init__.py`**:
```python
"""
UBLib - High-performance GPU communication library
"""

from .communicator import Communicator, CommunicatorOptions
from .types import CommType, DType

__version__ = "1.0.0"

__all__ = [
    "Communicator",
    "CommunicatorOptions",
    "CommType",
    "DType",
]
```

**`python/ublib/communicator.py`**:
```python
from typing import Optional, Callable, Any
from dataclasses import dataclass
import numpy as np
import torch

from . import _ublib_cpp  # C++ extension


@dataclass
class CommunicatorOptions:
    """Configuration options for Communicator creation"""
    use_multicast: bool = True
    use_mnnvl: bool = True
    num_comm_sm: int = 16
    timeout_sec: int = 110

    # For non-MPI bootstrapping
    allgather_fn: Optional[Callable] = None
    barrier_fn: Optional[Callable] = None


class Communicator:
    """
    High-performance GPU communication primitive.

    Supports AllGather, ReduceScatter, and P2P operations
    with overlap capabilities for compute kernels.
    """

    def __init__(
        self,
        myrank: Optional[int] = None,
        numranks: Optional[int] = None,
        mylocal: Optional[int] = None,
        numlocal: Optional[int] = None,
        mynode: Optional[int] = None,
        numnodes: Optional[int] = None,
        options: Optional[CommunicatorOptions] = None,
        use_mpi: bool = False,
    ):
        """
        Create a Communicator.

        Parameters
        ----------
        myrank, numranks, mylocal, numlocal, mynode, numnodes : int
            Rank topology information (required if not using MPI)
        options : CommunicatorOptions
            Configuration options
        use_mpi : bool
            Use MPI for bootstrapping (requires ublib built with MPI support)
        """
        if options is None:
            options = CommunicatorOptions()

        if use_mpi:
            self._comm = _ublib_cpp.create_communicator_mpi(options)
        else:
            if any(x is None for x in [myrank, numranks, mylocal, numlocal, mynode, numnodes]):
                raise ValueError("Must provide rank topology or use_mpi=True")
            self._comm = _ublib_cpp.create_communicator(
                myrank, numranks, mylocal, numlocal, mynode, numnodes, options
            )

    def register_buffer(
        self,
        buffer: Optional[torch.Tensor] = None,
        size_bytes: Optional[int] = None,
        allocate: bool = True,
    ) -> int:
        """
        Register a buffer for communication.

        Parameters
        ----------
        buffer : torch.Tensor, optional
            Existing buffer to register. If None, will allocate.
        size_bytes : int, optional
            Size in bytes (required if buffer is None)
        allocate : bool
            Whether to allocate memory (True) or use existing buffer (False)

        Returns
        -------
        handle : int
            Buffer handle for use in communication operations
        """
        if buffer is None and size_bytes is None:
            raise ValueError("Must provide either buffer or size_bytes")

        if buffer is not None:
            return self._comm.register_buffer_from_tensor(buffer, allocate)
        else:
            return self._comm.register_buffer(size_bytes, allocate)

    def allgather(
        self,
        handle: int,
        offset: int = 0,
        elements: Optional[int] = None,
        stream: Optional[Any] = None,
    ) -> None:
        """
        Perform in-place AllGather operation.

        Parameters
        ----------
        handle : int
            Buffer handle from register_buffer()
        offset : int
            Offset in elements
        elements : int, optional
            Number of elements (if None, uses full buffer)
        stream : torch.cuda.Stream or cudaStream_t, optional
            CUDA stream for async operation
        """
        if elements is None:
            elements = self._comm.get_buffer_size(handle) // 2  # Assuming 2-byte elements

        stream_ptr = self._get_stream_ptr(stream)
        self._comm.allgather(handle, offset, elements, stream_ptr)

    def reduce_scatter(
        self,
        handle: int,
        offset: int = 0,
        elements: Optional[int] = None,
        stream: Optional[Any] = None,
    ) -> None:
        """
        Perform in-place ReduceScatter operation.

        Parameters
        ----------
        handle : int
            Buffer handle from register_buffer()
        offset : int
            Offset in elements
        elements : int, optional
            Number of elements (if None, uses full buffer)
        stream : torch.cuda.Stream or cudaStream_t, optional
            CUDA stream for async operation
        """
        if elements is None:
            elements = self._comm.get_buffer_size(handle) // 2

        stream_ptr = self._get_stream_ptr(stream)
        self._comm.reduce_scatter(handle, offset, elements, stream_ptr)

    def reduce_scatter_strided_atomic(
        self,
        output: torch.Tensor,
        handle: int,
        offset: int,
        row_elements: int,
        col_elements: int,
        stride_elements: int,
        num_chunks: int,
        counters: torch.Tensor,
        stream: Optional[Any] = None,
    ) -> None:
        """
        Perform strided ReduceScatter with atomic synchronization.

        Used for overlapping with pipelined GEMM operations.
        """
        stream_ptr = self._get_stream_ptr(stream)
        self._comm.reduce_scatter_strided_atomic(
            output.data_ptr(),
            handle,
            offset,
            row_elements,
            col_elements,
            stride_elements,
            num_chunks,
            counters.data_ptr(),
            stream_ptr,
        )

    # Properties
    @property
    def rank(self) -> int:
        return self._comm.rank()

    @property
    def size(self) -> int:
        return self._comm.size()

    @property
    def local_rank(self) -> int:
        return self._comm.local_rank()

    @property
    def local_size(self) -> int:
        return self._comm.local_size()

    @staticmethod
    def _get_stream_ptr(stream: Optional[Any]) -> int:
        """Extract CUDA stream pointer from torch.cuda.Stream or int"""
        if stream is None:
            return 0
        if isinstance(stream, int):
            return stream
        if hasattr(stream, 'cuda_stream'):
            return stream.cuda_stream
        raise TypeError(f"Unsupported stream type: {type(stream)}")
```

#### Example Usage (Python)

```python
import torch
import ublib

# Create communicator
comm = ublib.Communicator(use_mpi=True)

# Register buffer
buffer = torch.randn(1024, 1024, dtype=torch.float16, device='cuda')
handle = comm.register_buffer(buffer, allocate=False)

# AllGather
stream = torch.cuda.Stream()
comm.allgather(handle, stream=stream)
stream.synchronize()

print(f"Rank {comm.rank}/{comm.size} completed AllGather")
```

---

## Integration with TransformerEngine

### Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                  TransformerEngine                       │
│                                                          │
│  ┌─────────────────────────────────────────────────┐   │
│  │    transformer_engine/common/                    │   │
│  │    comm_gemm_overlap/                            │   │
│  │                                                   │   │
│  │    ┌──────────────────────────────────────┐     │   │
│  │    │  comm_gemm_overlap.h/cpp             │     │   │
│  │    │                                       │     │   │
│  │    │  - CommOverlapCore                    │     │   │
│  │    │  - CommOverlapBase                    │     │   │
│  │    │  - CommOverlapP2PBase                 │     │   │
│  │    │                                       │     │   │
│  │    │  #include <ublib/ublib.h>  ◄─────────┼─────┼───┼─── Links to ublib
│  │    └──────────────────────────────────────┘     │   │
│  │                                                   │   │
│  └─────────────────────────────────────────────────┘   │
│                                                          │
│  ┌─────────────────────────────────────────────────┐   │
│  │    transformer_engine/pytorch/ops/fused/         │   │
│  │                                                   │   │
│  │    - UserbuffersForwardLinear                    │   │
│  │    - UserbuffersBackwardLinear                   │   │
│  │                                                   │   │
│  │    Uses comm_gemm_overlap C++ layer ▲           │   │
│  └───────────────────────────────────────┼───────────┘   │
└───────────────────────────────────────────┼───────────────┘
                                            │
                    ┌───────────────────────┘
                    │
            ┌───────▼────────┐
            │    libublib.so  │
            │                 │
            │  Shared library │
            └─────────────────┘
```

### Detailed Integration

#### 1. CMake Integration (C++ Level)

**`transformer_engine/CMakeLists.txt`**:
```cmake
cmake_minimum_required(VERSION 3.18)
project(TransformerEngine)

# Find ublib (installed on system or via env var)
find_package(Ublib 1.0 REQUIRED)

# Build TE's comm_gemm_overlap layer
add_library(transformer_engine_comm_gemm_overlap
    transformer_engine/common/comm_gemm_overlap/comm_gemm_overlap.cpp
)

target_link_libraries(transformer_engine_comm_gemm_overlap
    PUBLIC Ublib::ublib          # Link to ublib
)

target_include_directories(transformer_engine_comm_gemm_overlap
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/transformer_engine/common/include
)

# Main TE library
add_library(transformer_engine ...)
target_link_libraries(transformer_engine
    PRIVATE transformer_engine_comm_gemm_overlap
)
```

**How developers install ublib:**

Option A - System install:
```bash
# Install ublib first
cd ublib
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local
make install

# Then build TE (finds ublib automatically)
cd transformer_engine
mkdir build && cd build
cmake ..
make
```

Option B - Via environment variable:
```bash
export Ublib_DIR=/path/to/ublib/install/lib/cmake/Ublib

cd transformer_engine
mkdir build && cd build
cmake ..
make
```

Option C - FetchContent (development):
```cmake
# In TE's CMakeLists.txt (optional for development)
if(NOT TARGET Ublib::ublib)
    include(FetchContent)
    FetchContent_Declare(
        ublib
        GIT_REPOSITORY https://github.com/NVIDIA/ublib.git
        GIT_TAG v1.0.0
    )
    FetchContent_MakeAvailable(ublib)
endif()
```

#### 2. Code Changes in TE

**Before (current code):**
```cpp
// transformer_engine/common/comm_gemm_overlap/comm_gemm_overlap.cpp
#include "userbuffers/userbuffers.h"  // Local vendored header

void CommOverlapCore::initialize(...) {
    create_communicator_grouped2(&_ub_comm, ...);  // Direct call
}
```

**After (with ublib):**
```cpp
// transformer_engine/common/comm_gemm_overlap/comm_gemm_overlap.cpp
#include <ublib/ublib.h>  // External library header

void CommOverlapCore::initialize(...) {
    // Wrap ublib API in TE's abstraction
    _ub_comm = std::make_unique<ublib::Communicator>(
        ublib::create_communicator_grouped2(...)
    );
}
```

**Wrapper layer (minimal changes to TE code):**

Create `transformer_engine/common/comm_gemm_overlap/ub_wrapper.h`:
```cpp
#ifndef TE_UB_WRAPPER_H_
#define TE_UB_WRAPPER_H_

#include <ublib/ublib.h>

namespace transformer_engine {

// Thin wrapper to maintain TE's existing interface
// This allows minimal changes to existing TE code
using communicator = ublib::Communicator;

inline void allgather2_userbuff_inplace(
    int handler,
    int offset,
    int elements,
    communicator* comm,
    cudaStream_t stream = 0,
    cudaEvent_t launch_event = 0
) {
    comm->allgather(handler, offset, elements, stream, launch_event);
}

inline void reducescatter2_userbuff_inplace(
    int handler,
    int offset,
    int elements,
    communicator* comm,
    cudaStream_t stream = 0,
    cudaEvent_t launch_event = 0
) {
    comm->reduce_scatter(handler, offset, elements, stream, launch_event);
}

// ... other wrapper functions

} // namespace transformer_engine

#endif // TE_UB_WRAPPER_H_
```

Then in `comm_gemm_overlap.cpp`:
```cpp
#include "ub_wrapper.h"  // Instead of direct ublib include

// Rest of code remains largely unchanged!
```

#### 3. Python Package Integration

**`transformer_engine/setup.py`**:
```python
from setuptools import setup, Extension
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

# Check if ublib is installed
ublib_root = os.environ.get('UBLIB_ROOT', '/usr/local')
ublib_include = os.path.join(ublib_root, 'include')
ublib_lib = os.path.join(ublib_root, 'lib')

ext_modules = [
    CUDAExtension(
        name='transformer_engine_torch',
        sources=[
            'transformer_engine/common/comm_gemm_overlap/comm_gemm_overlap.cpp',
            # ... other sources
        ],
        include_dirs=[
            ublib_include,  # Add ublib headers
            'transformer_engine/common/include',
        ],
        library_dirs=[ublib_lib],
        libraries=['ublib'],  # Link to libublib.so
        runtime_library_dirs=[ublib_lib] if os.name != 'nt' else [],
    )
]

setup(
    name='transformer_engine',
    version='1.11.0',
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension},
    install_requires=[
        'torch>=2.0',
        # Note: ublib (C++ library) is expected to be pre-installed
        # OR we can add 'ublib' here if we publish ublib to PyPI as well
    ],
)
```

**Installation instructions for TE developers:**

```bash
# Step 1: Install ublib
pip install ublib  # If we publish to PyPI
# OR
cd ublib && mkdir build && cd build && cmake .. && make install

# Step 2: Install TE (now finds ublib)
cd transformer_engine
pip install -e .
```

#### 4. Shared Library Location

**Where does `libublib.so` live?**

**Option A - System install** (recommended for production):
```
/usr/local/lib/libublib.so
/usr/local/include/ublib/
```

**Option B - Conda environment**:
```
$CONDA_PREFIX/lib/libublib.so
$CONDA_PREFIX/include/ublib/
```

**Option C - Custom location** (development):
```
export LD_LIBRARY_PATH=/path/to/ublib/lib:$LD_LIBRARY_PATH
export UBLIB_ROOT=/path/to/ublib
```

**Option D - Bundled with Python package**:
If we publish `ublib` to PyPI, it can include the `.so`:
```
site-packages/ublib/
├── __init__.py
├── _ublib_cpp.so          # Python extension
└── lib/
    └── libublib.so        # Shared library (bundled)
```

Then `setup.py` can use:
```python
import ublib
ublib_lib = os.path.join(ublib.__path__[0], 'lib')
```

---

## Distribution Options

### What are the options for distributing ublib?

#### Option 1: Traditional C++ Library Distribution

**Mechanism:**
- Build and install via CMake: `make install`
- Provides `libublib.so` + headers in standard locations
- Creates CMake config files for `find_package(Ublib)`

**How users install:**
```bash
git clone https://github.com/NVIDIA/ublib.git
cd ublib
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local
make -j
sudo make install
```

**Pros:**
- ✅ Standard C++ workflow
- ✅ Works for C++ projects that don't use Python
- ✅ Full control over build options (MPI, CUDA arch, etc.)

**Cons:**
- ⚠️ Users must build from source
- ⚠️ Requires CMake, CUDA toolkit, etc.

**Best for:** C++-first projects, HPC environments

---

#### Option 2: PyPI Python Package

**Mechanism:**
- Publish `ublib` to PyPI: `pip install ublib`
- Package includes pre-built `.so` for common platforms
- Use `scikit-build-core` or `setuptools` with binary wheels

**How users install:**
```bash
pip install ublib
```

**Package structure:**
```
ublib-1.0.0-cp310-cp310-linux_x86_64.whl
└── ublib/
    ├── __init__.py
    ├── _ublib_cpp.cpython-310-x86_64-linux-gnu.so   # Python extension
    └── lib/
        └── libublib.so  # Shared C++ library (bundled)
```

**Pros:**
- ✅ Easiest for Python users: `pip install ublib`
- ✅ Pre-built binaries (no compilation needed)
- ✅ Standard Python packaging

**Cons:**
- ⚠️ Wheel size can be large (separate wheel per Python version + platform)
- ⚠️ CUDA version compatibility challenges (need wheels for CUDA 11.8, 12.x, etc.)
- ⚠️ C++ projects must depend on Python package (possible but awkward)

**Best for:** Python-first users, rapid prototyping

---

#### Option 3: Conda Package

**Mechanism:**
- Publish to `conda-forge` or NVIDIA's conda channel
- Separate packages for C++ library and Python bindings

**How users install:**
```bash
conda install -c nvidia ublib
```

**Package structure:**
```
ublib (C++ library):
  - lib/libublib.so
  - include/ublib/

python-ublib (Python bindings):
  - lib/python3.10/site-packages/ublib/
  - Depends on: ublib
```

**Pros:**
- ✅ Handles C++ and Python dependencies cleanly
- ✅ Good CUDA version management
- ✅ Popular in ML/HPC communities
- ✅ Can specify exact CUDA runtime version

**Cons:**
- ⚠️ Requires conda infrastructure
- ⚠️ More packaging complexity

**Best for:** Users already in conda ecosystem, NVIDIA ecosystem

---

#### Option 4: Docker Images

**Mechanism:**
- Provide Docker images with ublib pre-installed
- Base images for different CUDA versions

**How users use:**
```dockerfile
FROM nvidia/ublib:1.0.0-cuda12.3
# ublib already installed and ready to use
```

**Pros:**
- ✅ Zero installation hassle
- ✅ Reproducible environments
- ✅ Good for CI/CD

**Cons:**
- ⚠️ Requires Docker/containerization
- ⚠️ Not suitable for all workflows

**Best for:** Production deployments, cloud environments

---

#### Option 5: Hybrid Approach (Recommended)

Combine multiple distribution methods:

1. **Source + CMake** (Option 1) - For developers and custom builds
2. **PyPI wheels** (Option 2) - For Python users
3. **Conda packages** (Option 3) - For conda users
4. **Docker images** (Option 4) - For production/cloud

**Decision matrix:**

| User Type | Recommended Distribution |
|-----------|-------------------------|
| Python developer (PyTorch/JAX) | `pip install ublib` |
| C++ developer | CMake install from source |
| HPC/ML researcher with conda | `conda install ublib` |
| Production deployment | Docker image |
| TE developer (integrating ublib) | CMake + pkg-config or pip |

---

### Recommended Distribution Strategy for TE Integration

**For TE Developers:**

**Option A - Development workflow:**
```bash
# Clone and install ublib locally
git clone https://github.com/NVIDIA/ublib.git
cd ublib && mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/.local
make install

# Set environment for TE build
export CMAKE_PREFIX_PATH=$HOME/.local:$CMAKE_PREFIX_PATH

# Build TE (automatically finds ublib)
cd transformer_engine
pip install -e .
```

**Option B - CI/CD workflow:**
```bash
# In TE's CI pipeline
pip install ublib  # If ublib is on PyPI
# OR
conda install -c nvidia ublib  # If using conda

# Then build TE
pip install -e .
```

**Option C - Vendored (temporary during migration):**
```cmake
# In TE's CMakeLists.txt
FetchContent_Declare(
    ublib
    GIT_REPOSITORY https://github.com/NVIDIA/ublib.git
    GIT_TAG v1.0.0
)
FetchContent_MakeAvailable(ublib)
```

---

## What is ABI?

### ABI = Application Binary Interface

**Definition:**
The ABI defines how compiled code (binaries) interact at the machine level:
- Function calling conventions (how arguments are passed)
- Data structure layout in memory
- Name mangling (how C++ names are encoded)
- Virtual table layout
- Exception handling mechanisms

**Why it matters:**

**ABI-stable library:**
```
libublib.so v1.0  ←─ App compiled against v1.0
                  ←─ App compiled against v1.1  ✅ Still works!
```

**ABI-unstable library:**
```
libublib.so v1.1  ←─ App compiled against v1.0  ❌ Crashes or undefined behavior!
```

### ABI Stability Considerations for UBLib

**If we DON'T need ABI stability:**
- ✅ C++ API with templates, inline functions, etc.
- ✅ Can change struct layouts between versions
- ✅ Easier to develop and maintain
- ⚠️ All consumers must recompile when ublib updates

**If we NEED ABI stability:**
- ✅ Can update ublib without recompiling consumers
- ⚠️ Must use C API or pimpl idiom (pointer to implementation)
- ⚠️ More restrictive design

**Recommendation for ublib:**
- **Don't worry about ABI stability initially**
- Use modern C++ API
- TE and ublib can be versioned together
- Users rebuild TE when ublib updates (standard for C++ libraries)

**If ABI stability becomes important later:**
Use the **pimpl idiom** (already in design):

```cpp
// ublib/communicator.h (public header - ABI stable)
class Communicator {
public:
    void allgather(...);  // Non-inline, stable ABI
private:
    struct Impl;  // Forward declaration
    std::unique_ptr<Impl> impl_;  // Pointer to implementation
};

// communicator.cpp (implementation - can change freely)
struct Communicator::Impl {
    // Internal details - changes don't affect ABI
    int myrank;
    void* gpu_ptrs;
    // ...
};
```

---

## Migration Path

### Phase 1: Create UBLib Repository (Week 1-2)

**Tasks:**
1. ✅ Create `ublib` repository
2. ✅ Set up CMake build system
3. ✅ Copy userbuffers code from TE
4. ✅ Design and implement C++ API (refactor to match design)
5. ✅ Add basic tests
6. ✅ Set up CI (build, test)

**Deliverables:**
- Working `libublib.so` that can be built standalone
- C++ API documentation
- CMake config files for `find_package()`

---

### Phase 2: Python Bindings (Week 3)

**Tasks:**
1. ✅ Implement pybind11 bindings
2. ✅ Create Pythonic wrapper layer
3. ✅ Python tests (pytest)
4. ✅ Python documentation

**Deliverables:**
- `pip install ublib` works locally
- Python API documentation

---

### Phase 3: Update TE to Use UBLib (Week 4-5)

**Tasks:**
1. ✅ Update TE's CMakeLists.txt to find ublib
2. ✅ Create wrapper layer (`ub_wrapper.h`) in TE
3. ✅ Update TE's `comm_gemm_overlap.cpp` to use ublib
4. ✅ Remove vendored userbuffers code from TE
5. ✅ Update TE's CI to install ublib first
6. ✅ Test TE end-to-end with external ublib

**Deliverables:**
- TE successfully builds with external ublib
- All TE tests pass
- Documentation for TE developers on using ublib

---

### Phase 4: Distribution (Week 6)

**Tasks:**
1. ✅ Set up PyPI publishing (if doing pip distribution)
2. ✅ Create conda recipe (if doing conda distribution)
3. ✅ Build Docker images (if doing Docker distribution)
4. ✅ Public documentation and tutorials

**Deliverables:**
- UBLib available via chosen distribution channels
- Public documentation website
- Example projects showing integration

---

## Open Questions

### 1. Repository and Naming
- ✅ **Decided:** Call it `ublib`
- ❓ **Open:** GitHub org? `NVIDIA/ublib` or separate org?
- ❓ **Open:** License? (Apache 2.0, MIT, BSD?)

### 2. MPI Support
- ✅ **Decided:** Keep MPI support as compile-time option
- ❓ **Open:** Separate builds with/without MPI? (e.g., `ublib` vs `ublib-mpi`)

### 3. Side Repo Variant
- ⏸️ **Deferred:** Merge functionality from side repo with different flavor
- ❓ **Open:** What are the differences? Can they be unified?

### 4. Versioning
- ❓ **Open:** Semantic versioning (1.0.0, 1.1.0, 2.0.0)?
- ❓ **Open:** Release cadence? Align with TE releases or independent?

### 5. Distribution Strategy
- ❓ **Open:** Which distribution methods to support? (See [Distribution Options](#distribution-options))
- ❓ **Open:** Priority order for implementation?

### 6. Backward Compatibility
- ❓ **Open:** Do we need to support existing TE code without changes?
- ❓ **Open:** Deprecation policy for API changes?

### 7. Performance Testing
- ❓ **Open:** Benchmark suite to ensure no performance regression vs. vendored version?

### 8. Documentation
- ❓ **Open:** Hosting? (GitHub Pages, Read the Docs, custom site?)
- ❓ **Open:** Include performance tuning guide?

---

## Next Steps

1. **Get feedback on this design** from TE team and stakeholders
2. **Decide on distribution strategy** (see recommendations in [Distribution Options](#distribution-options))
3. **Create `ublib` repository** with basic structure
4. **Implement Phase 1** (standalone C++ library)
5. **Prototype TE integration** to validate design

---

## Appendix

### Key Design Principles

1. **Minimal disruption to TE**: Wrapper layer keeps TE code changes small
2. **Standard practices**: Use industry-standard patterns (CMake, pybind11, etc.)
3. **Flexibility**: Support multiple distribution and integration methods
4. **Performance**: Zero overhead from abstraction (inline, templates where appropriate)
5. **Maintainability**: Clear separation between ublib and TE

### References

- Current TE userbuffers: `transformer_engine/common/comm_gemm_overlap/userbuffers/`
- TE comm overlap: `transformer_engine/common/comm_gemm_overlap/comm_gemm_overlap.cpp`
- Python usage: `transformer_engine/pytorch/ops/fused/userbuffers_*.py`

---

**Document Version:** 1.0
**Last Updated:** 2026-02-09
**Authors:** Design discussion with TE team
