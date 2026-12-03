cmake_minimum_required(VERSION 3.22)

# Extension module metal_aperture_ie.core._fortran: the Fortran/OpenMP kernels
# of co-lib-IEoperators in src/fortran, compiled with the flags of their
# MATLAB make.m files. Built by scikit-build-core (pyproject.toml).
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX Fortran)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_Fortran_COMPILER_ID STREQUAL "GNU"
   OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "GNU gfortran/g++ are required (the kernel flags "
                        "and the OpenMP runtime are GNU-specific).")
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

set(FORTRAN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/fortran")
set(ZTRI_KERNELS
    "${FORTRAN_DIR}/project_rwg_modes_openmp.F90"
    "${FORTRAN_DIR}/evaluate_static_ewald_real_block_openmp.F90")
set(STATIC_KERNELS
    "${FORTRAN_DIR}/P_assemble7_par.F90"
    "${FORTRAN_DIR}/L_num_an.F90"
    "${FORTRAN_DIR}/utilities.F90")
set(BINDINGS "${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/fortran_c_bindings.F90")

pybind11_add_module(_fortran MODULE
    src/bindings/fortran_module.cpp ${BINDINGS} ${ZTRI_KERNELS} ${STATIC_KERNELS})

# Flags of co-lib-IEoperators/src/Ztri_shielded_layered/make.m and of
# Ptri_static/make.m, Ltri_sh_only_static/make.m.
set_source_files_properties(${BINDINGS} ${ZTRI_KERNELS}
    PROPERTIES COMPILE_OPTIONS "-O3;-DNDEBUG;-ffree-line-length-none")
set_source_files_properties(${STATIC_KERNELS}
    PROPERTIES COMPILE_OPTIONS "-O3;-fwrapv;-DNDEBUG;-fallow-argument-mismatch")

# GNU OpenMP. One OpenMP runtime for the Fortran kernels and the C++
# binding (omp_max_threads reports the setting of the kernels).
target_compile_options(_fortran PRIVATE -fopenmp)
target_link_options(_fortran PRIVATE -fopenmp)
if(WIN32 AND MINGW)
    # Static GCC, gfortran and libgomp runtimes, as the original extension
    # and the MATLAB MEX files: no MinGW DLLs needed at run time.
    target_link_options(_fortran PRIVATE -static -static-libgcc
                        -static-libstdc++)
endif()
# On Linux and macOS the GCC runtimes (libgomp, libgfortran, libstdc++) are
# linked dynamically from the Pixi environment: the conda-forge GCC specs
# (conda-gcc-specs) add an RPATH to the environment's lib directory.

install(TARGETS _fortran DESTINATION metal_aperture_ie/core)
