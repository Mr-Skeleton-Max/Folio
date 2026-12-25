cmake_minimum_required(VERSION 3.16)
project(folio_train LANGUAGES CXX C)
set(SOC_VERSION Ascend910B3)
set(RUN_MODE npu)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
ascendc_library(folio_train SHARED folio_train.cpp qkv.cpp
    encode.cpp encode_grad.cpp rank.cpp sparse.cpp normalize.cpp taps.cpp state.cpp matrix_reader.cpp expiry.cpp
    moments.cpp match.cpp matrix_grad.cpp state_mix.cpp route.cpp score.cpp stream_rows.cpp)
