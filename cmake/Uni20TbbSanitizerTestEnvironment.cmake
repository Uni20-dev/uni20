# CTest reads this file before it runs tests, in sanitizer builds that use a
# prebuilt oneTBB. See uni20_configure_tbb_sanitizers().
if(NOT DEFINED ENV{TBB_ENABLE_SANITIZERS})
  set(ENV{TBB_ENABLE_SANITIZERS} 1)
endif()
