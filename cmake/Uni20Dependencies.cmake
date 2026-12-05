# -----------------------------------------------------------------------------
# \brief Unified dependency handler for uni20 external projects.
#
# Usage:
#   uni20_add_dependency(NAME <name>
#                        VERSION <version>
#                        TARGET <imported-target>
#                        REPO <git-url>
#                        TAG <git-tag>
#                        [COMPONENTS <comp1;comp2>]
#                        [SETTINGS <key1=value1;key2=value2>]
#                        [DEFAULTS <key1=value1;key2=value2>])
#
# Behavior:
#   1. UNI20_USE_SYSTEM_<NAME>=AUTO (default): try system package, then fetch.
#   2. UNI20_USE_SYSTEM_<NAME>=ON: require a system package (fail if missing).
#   3. UNI20_USE_SYSTEM_<NAME>=OFF: skip system package lookup and fetch.
#   In every mode, a target that already exists is linked as it is, after the
#   minimum-version check (docs/development/cmake_consumers.md).
#   4. Apply DEFAULTS only for undefined variables, then required SETTINGS,
#      before FetchContent_MakeAvailable(). Both are scoped to the dependency.
#   5. Exports two cache variables:
#        UNI20_<NAME>_SOURCE  ("system" | "fetched")
#        UNI20_<NAME>_TARGET  (<imported target name>)
# -----------------------------------------------------------------------------

function(_uni20_normalize_dependency_mode input_value output_var)
  string(TOUPPER "${input_value}" _mode)

  if(_mode STREQUAL "TRUE" OR _mode STREQUAL "YES" OR _mode STREQUAL "1")
    set(_mode "ON")
  elseif(_mode STREQUAL "FALSE" OR _mode STREQUAL "NO" OR _mode STREQUAL "0")
    set(_mode "OFF")
  endif()

  if(NOT (_mode STREQUAL "AUTO" OR _mode STREQUAL "ON" OR _mode STREQUAL "OFF"))
    message(FATAL_ERROR
      "Invalid dependency mode '${input_value}'. Expected one of: AUTO, ON, OFF.")
  endif()

  set(${output_var} "${_mode}" PARENT_SCOPE)
endfunction()

function(_uni20_is_internal_path input_path output_var)
  set(_is_internal FALSE)
  if(input_path)
    file(TO_CMAKE_PATH "${input_path}" _candidate_path)
    foreach(_root IN ITEMS
            "${UNI20_FETCHCONTENT_BASE_DIR}"
            "${UNI20_FETCHCONTENT_SOURCE_BASE_DIR}"
            "${PROJECT_SOURCE_DIR}/.cmake/third_party")
      if(NOT _root)
        continue()
      endif()
      file(TO_CMAKE_PATH "${_root}" _root_norm)
      if(_candidate_path STREQUAL _root_norm)
        set(_is_internal TRUE)
      else()
        string(FIND "${_candidate_path}" "${_root_norm}/" _prefix_pos)
        if(_prefix_pos EQUAL 0)
          set(_is_internal TRUE)
        endif()
      endif()
    endforeach()
  endif()

  set(${output_var} "${_is_internal}" PARENT_SCOPE)
endfunction()

function(_uni20_is_numeric_version version_string output_var)
  string(REGEX MATCH "^[0-9]+(\\.[0-9]+)*([.-][0-9A-Za-z]+)*$" _is_numeric "${version_string}")
  if(_is_numeric)
    set(${output_var} TRUE PARENT_SCOPE)
  else()
    set(${output_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

function(_uni20_select_best_external_considered_candidate dep_name output_version output_config)
  set(_best_version "")
  set(_best_config "")

  if(DEFINED ${dep_name}_CONSIDERED_VERSIONS AND NOT "${${dep_name}_CONSIDERED_VERSIONS}" STREQUAL "")
    set(_versions "${${dep_name}_CONSIDERED_VERSIONS}")
    set(_configs "${${dep_name}_CONSIDERED_CONFIGS}")
    list(LENGTH _versions _versions_len)
    list(LENGTH _configs _configs_len)
    math(EXPR _last_idx "${_versions_len} - 1")

    foreach(_idx RANGE 0 ${_last_idx})
      list(GET _versions ${_idx} _candidate_version)
      if(NOT _candidate_version)
        continue()
      endif()

      set(_candidate_config "")
      if(_idx LESS _configs_len)
        list(GET _configs ${_idx} _candidate_config)
        _uni20_is_internal_path("${_candidate_config}" _candidate_is_internal)
        if(_candidate_is_internal)
          continue()
        endif()
      endif()

      if(NOT _best_version OR _best_version VERSION_LESS _candidate_version)
        set(_best_version "${_candidate_version}")
        set(_best_config "${_candidate_config}")
      endif()
    endforeach()
  endif()

  set(${output_version} "${_best_version}" PARENT_SCOPE)
  set(${output_config} "${_best_config}" PARENT_SCOPE)
endfunction()

# A target that exists before Uni20 resolves the dependency is linked as it is,
# because Uni20 cannot fetch a replacement under the same name. A parent's
# find_package() leaves <Name>_VERSION visible in Uni20's scope, so a known
# version below Uni20's minimum is rejected at configure time. A target with no
# recorded version, such as one the parent built from source, is accepted.
function(_uni20_check_existing_dependency_target dep_name dep_version dep_target)
  if(NOT dep_version OR NOT TARGET ${dep_target} OR NOT DEFINED ${dep_name}_VERSION)
    return()
  endif()
  set(_existing_version "${${dep_name}_VERSION}")
  _uni20_is_numeric_version("${_existing_version}" _existing_version_is_numeric)
  if(_existing_version_is_numeric AND _existing_version VERSION_LESS dep_version)
    message(FATAL_ERROR
      "Uni20 requires ${dep_name} >= ${dep_version}, but target '${dep_target}' already "
      "exists with ${dep_name} ${_existing_version}. Uni20 cannot replace an existing "
      "target, so provide ${dep_name} >= ${dep_version} before adding Uni20, or let "
      "Uni20 resolve ${dep_name} itself.")
  endif()
endfunction()

function(uni20_dependency_option option_var dependency_label default_value)
  if(NOT option_var)
    message(FATAL_ERROR "uni20_dependency_option() requires option_var")
  endif()

  if(NOT dependency_label)
    set(dependency_label "${option_var}")
  endif()

  # Test for an empty argument: if(NOT) would also treat an OFF default as missing.
  if("${default_value}" STREQUAL "")
    set(default_value "AUTO")
  endif()

  _uni20_normalize_dependency_mode("${default_value}" _default_mode)

  set(_help
      "How to resolve ${dependency_label}: AUTO (prefer system, fallback fetch), ON (require system), OFF (fetch unless the target already exists)")

  if(DEFINED ${option_var})
    set(_raw_mode "${${option_var}}")
  else()
    set(_raw_mode "${_default_mode}")
  endif()

  _uni20_normalize_dependency_mode("${_raw_mode}" _current_mode)
  set(${option_var} "${_current_mode}" CACHE STRING "${_help}" FORCE)

  set_property(CACHE ${option_var} PROPERTY STRINGS AUTO ON OFF)
endfunction()

function(uni20_add_dependency)
  cmake_parse_arguments(DEP "" "NAME;VERSION;TARGET;REPO;TAG" "COMPONENTS;SETTINGS;DEFAULTS" ${ARGN})

  if(NOT DEP_NAME)
    message(FATAL_ERROR "uni20_add_dependency() requires NAME parameter")
  endif()
  if(NOT DEFINED DEP_TARGET OR DEP_TARGET STREQUAL "")
    message(FATAL_ERROR "uni20_add_dependency() requires TARGET parameter")
  endif()

  string(TOUPPER "${DEP_NAME}" NAME_UPPER)
  string(TOLOWER "${DEP_NAME}" NAME_LOWER)

  # Check an existing target before package lookup, which can replace
  # <Name>_VERSION with the version of a different installation.
  set(_uni20_existing_target FALSE)
  set(_uni20_existing_target_version "")
  if(TARGET ${DEP_TARGET})
    set(_uni20_existing_target TRUE)
    _uni20_check_existing_dependency_target("${DEP_NAME}" "${DEP_VERSION}" "${DEP_TARGET}")
    if(DEFINED ${DEP_NAME}_VERSION)
      set(_uni20_existing_target_version "${${DEP_NAME}_VERSION}")
    endif()
  endif()

  set(use_system_var "UNI20_USE_SYSTEM_${NAME_UPPER}")
  if(NOT DEFINED ${use_system_var})
    uni20_dependency_option(${use_system_var} "${DEP_NAME}" AUTO)
  else()
    _uni20_normalize_dependency_mode("${${use_system_var}}" _uni20_normalized_mode)
    set(${use_system_var} "${_uni20_normalized_mode}")
  endif()

  set(source_var   "UNI20_${NAME_UPPER}_SOURCE")
  set(target_var   "UNI20_${NAME_UPPER}_TARGET")
  set(version_var  "UNI20_${NAME_UPPER}_VERSION")
  set(dir_var      "UNI20_${NAME_UPPER}_DIR")
  set(detected_var "UNI20_DETECTED_${NAME_UPPER}")

  set(_uni20_use_system_mode "${${use_system_var}}")

  set(_uni20_found_system_package FALSE)
  set(_uni20_try_system_lookup FALSE)
  set(_uni20_require_system FALSE)
  set(_uni20_system_probe_reason "")
  set(_uni20_system_candidate_version "")
  set(_uni20_system_candidate_config "")
  set(_uni20_ignored_cached_dir "")

  if(_uni20_use_system_mode STREQUAL "AUTO")
    set(_uni20_try_system_lookup TRUE)
  elseif(_uni20_use_system_mode STREQUAL "ON")
    set(_uni20_try_system_lookup TRUE)
    set(_uni20_require_system TRUE)
  endif()

  if(_uni20_try_system_lookup)
    # Resolution strategy:
    #  1) Ignore stale Uni20-managed cached <Package>_DIR entries.
    #  2) Probe CONFIG packages first (with optional version constraints).
    #  3) For versioned lookups, report explicit "found but too old" when possible.
    #  4) In AUTO mode, fetch when no compatible system package is available.

    # If a previous configure cached <Package>_DIR to a Uni20-managed FetchContent
    # location, clear it before probing for a real system package.
    if(DEFINED ${DEP_NAME}_DIR AND NOT "${${DEP_NAME}_DIR}" STREQUAL "")
      set(_uni20_cached_dep_dir "${${DEP_NAME}_DIR}")
      _uni20_is_internal_path("${_uni20_cached_dep_dir}" _uni20_cached_dep_dir_internal)
      if(_uni20_cached_dep_dir_internal)
        set(_uni20_ignored_cached_dir "${_uni20_cached_dep_dir}")
        unset(${DEP_NAME}_DIR CACHE)
      endif()
    endif()

    # When a minimum version is requested, use CONFIG mode so CMake can verify
    # the package version from a *ConfigVersion.cmake file. Module-mode finders
    # (for example FindGTest) may report FOUND without providing version metadata.
    # In that case we cannot verify compatibility and should fall back to fetching.
    if(DEP_VERSION)
      if(DEP_COMPONENTS)
        find_package(${DEP_NAME} ${DEP_VERSION} QUIET CONFIG
                     NO_CMAKE_PACKAGE_REGISTRY
                     COMPONENTS ${DEP_COMPONENTS})
      else()
        find_package(${DEP_NAME} ${DEP_VERSION} QUIET CONFIG
                     NO_CMAKE_PACKAGE_REGISTRY)
      endif()

      if(TARGET ${DEP_TARGET})
        set(_uni20_found_system_package TRUE)
      elseif(DEFINED ${DEP_NAME}_FOUND AND ${DEP_NAME}_FOUND)
        set(_uni20_found_system_package TRUE)
      endif()

      if(NOT _uni20_found_system_package)
        _uni20_select_best_external_considered_candidate(
          "${DEP_NAME}"
          _uni20_system_candidate_version
          _uni20_system_candidate_config
        )

        if(_uni20_system_candidate_version)
          _uni20_is_numeric_version("${_uni20_system_candidate_version}" _uni20_candidate_version_is_numeric)
          if(_uni20_candidate_version_is_numeric)
            if(_uni20_system_candidate_version VERSION_LESS DEP_VERSION)
              set(_uni20_system_probe_reason "insufficient-version")
            endif()
          else()
            set(_uni20_system_candidate_version "")
            set(_uni20_system_candidate_config "")
          endif()
        endif()
      endif()
    else()
      if(DEP_COMPONENTS)
        find_package(${DEP_NAME} QUIET CONFIG
                     NO_CMAKE_PACKAGE_REGISTRY
                     COMPONENTS ${DEP_COMPONENTS})
      else()
        find_package(${DEP_NAME} QUIET CONFIG
                     NO_CMAKE_PACKAGE_REGISTRY)
      endif()

      # If no explicit version was requested and config mode did not find a package,
      # allow a module-mode fallback.
      if(NOT (DEFINED ${DEP_NAME}_FOUND AND ${DEP_NAME}_FOUND))
        if(DEP_COMPONENTS)
          find_package(${DEP_NAME} QUIET MODULE COMPONENTS ${DEP_COMPONENTS})
        else()
          find_package(${DEP_NAME} QUIET MODULE)
        endif()
      endif()
    endif()

  if(NOT _uni20_found_system_package AND (NOT DEP_VERSION))
      # In no-version mode, system package detection is based on target existence
      # or package-found variables reported by CONFIG/MODULE finders.
      if(TARGET ${DEP_TARGET})
        set(_uni20_found_system_package TRUE)
      elseif(DEFINED ${DEP_NAME}_FOUND AND ${DEP_NAME}_FOUND)
        set(_uni20_found_system_package TRUE)
      endif()
    endif()
  endif()

  set(_uni20_ignored_cached_dir_is_expected_fetch_source FALSE)
  if(_uni20_ignored_cached_dir)
    set(_uni20_expected_fetch_source_dirs)
    list(APPEND _uni20_expected_fetch_source_dirs
      "${UNI20_FETCHCONTENT_SOURCE_BASE_DIR}/${NAME_LOWER}-src"
      "${UNI20_FETCHCONTENT_SOURCE_BASE_DIR}/${DEP_NAME}-src")

    file(TO_CMAKE_PATH "${_uni20_ignored_cached_dir}" _uni20_ignored_cached_dir_norm)
    foreach(_uni20_expected_fetch_source_dir IN LISTS _uni20_expected_fetch_source_dirs)
      if(NOT _uni20_expected_fetch_source_dir)
        continue()
      endif()
      file(TO_CMAKE_PATH "${_uni20_expected_fetch_source_dir}" _uni20_expected_fetch_source_dir_norm)
      if(_uni20_ignored_cached_dir_norm STREQUAL _uni20_expected_fetch_source_dir_norm)
        set(_uni20_ignored_cached_dir_is_expected_fetch_source TRUE)
      else()
        string(FIND "${_uni20_ignored_cached_dir_norm}" "${_uni20_expected_fetch_source_dir_norm}/" _uni20_prefix_pos)
        if(_uni20_prefix_pos EQUAL 0)
          set(_uni20_ignored_cached_dir_is_expected_fetch_source TRUE)
        endif()
      endif()
    endforeach()
  endif()

  # An existing target is linked in every mode. With OFF, Uni20 cannot fetch a
  # second copy under the same name.
  if(_uni20_existing_target)
    set(_uni20_found_system_package TRUE)
  endif()

  if(NOT _uni20_found_system_package)
    if(_uni20_require_system)
      if(_uni20_system_probe_reason STREQUAL "insufficient-version")
        if(_uni20_system_candidate_config)
          message(FATAL_ERROR
            "${use_system_var}=ON requires ${DEP_NAME} >= ${DEP_VERSION}, "
            "but the best system candidate is ${_uni20_system_candidate_version} "
            "at '${_uni20_system_candidate_config}'.")
        else()
          message(FATAL_ERROR
            "${use_system_var}=ON requires ${DEP_NAME} >= ${DEP_VERSION}, "
            "but the best system candidate is ${_uni20_system_candidate_version}.")
        endif()
      elseif(_uni20_ignored_cached_dir AND NOT _uni20_ignored_cached_dir_is_expected_fetch_source)
        message(FATAL_ERROR
          "${use_system_var}=ON requires a system installation of ${DEP_NAME}, "
          "but an ignored cached local path was found at '${_uni20_ignored_cached_dir}' and "
          "no valid system package was detected.")
      else()
        message(FATAL_ERROR
          "${use_system_var}=ON requires a system installation of ${DEP_NAME}, "
          "but target '${DEP_TARGET}' was not found. "
          "Use ${use_system_var}=AUTO for fallback fetch, or OFF to force fetch.")
      endif()
    endif()

    # Optional dependency features belong to the parent when explicitly set.
    foreach(setting IN LISTS DEP_DEFAULTS)
      if(NOT setting MATCHES "^([^:=]+)(:([^=]+))?=(.*)$")
        message(FATAL_ERROR "Invalid DEFAULTS entry '${setting}' for ${DEP_NAME}; expected VAR=VALUE or VAR:TYPE=VALUE")
      endif()
      if(NOT DEFINED ${CMAKE_MATCH_1})
        set(${CMAKE_MATCH_1} "${CMAKE_MATCH_4}")
      endif()
    endforeach()

    if(DEP_SETTINGS)
      foreach(setting IN LISTS DEP_SETTINGS)
        if(NOT setting MATCHES "^([^:=]+)(:([^=]+))?=(.*)$")
          message(FATAL_ERROR "Invalid SETTINGS entry '${setting}' for ${DEP_NAME}; expected VAR=VALUE or VAR:TYPE=VALUE")
        endif()

        set(var "${CMAKE_MATCH_1}")
        set(value "${CMAKE_MATCH_4}")

        # Apply Uni20's dependency settings only inside this function and its
        # fetched subdirectory; the parent may use the same package elsewhere.
        # Optional :TYPE annotations remain accepted but no cache is written.
        set(${var} "${value}")
      endforeach()
    endif()

    include(FetchContent)
    set(_uni20_dependency_build_options)
    if(NOT UNI20_BUILD_EXTERNAL_TESTS)
      list(APPEND _uni20_dependency_build_options EXCLUDE_FROM_ALL)
    endif()
    set(_uni20_fetchcontent_paths
      SOURCE_DIR "${UNI20_FETCHCONTENT_SOURCE_BASE_DIR}/${NAME_LOWER}-src"
      BINARY_DIR "${UNI20_FETCHCONTENT_BASE_DIR}/${NAME_LOWER}-build")

    FetchContent_Declare(
      ${DEP_NAME}
      GIT_REPOSITORY ${DEP_REPO}
      GIT_TAG ${DEP_TAG}
      SYSTEM
      ${_uni20_dependency_build_options}
      ${_uni20_fetchcontent_paths}
    )

    if(DEFINED DEP_REPO)
      set(repo_info "${DEP_REPO}")
      if(DEFINED DEP_TAG)
        string(APPEND repo_info " (tag ${DEP_TAG})")
      endif()
    else()
      set(repo_info "(no repository URL)")
    endif()

    if(_uni20_use_system_mode STREQUAL "AUTO")
      if(_uni20_ignored_cached_dir AND NOT _uni20_ignored_cached_dir_is_expected_fetch_source)
        message(STATUS
          "Ignoring cached local ${DEP_NAME}_DIR='${_uni20_ignored_cached_dir}' while resolving system ${DEP_NAME}.")
      endif()

      if(_uni20_system_probe_reason STREQUAL "insufficient-version")
        if(_uni20_system_candidate_config)
          message(STATUS
            "System ${DEP_NAME} found (${_uni20_system_candidate_version} at ${_uni20_system_candidate_config}) "
            "but requires >= ${DEP_VERSION}. Fetching from ${repo_info}")
        else()
          message(STATUS
            "System ${DEP_NAME} found (${_uni20_system_candidate_version}) "
            "but requires >= ${DEP_VERSION}. Fetching from ${repo_info}")
        endif()
      else()
        message(STATUS
          "Compatible system ${DEP_NAME} package not found. Fetching from ${repo_info}")
      endif()
    else()
      message(STATUS "Fetching ${DEP_NAME} from ${repo_info}")
    endif()

    FetchContent_MakeAvailable(${DEP_NAME})
    # A dependency provider or FetchContent's find_package() can supply an
    # installed target without configuring a dependency source directory.
    if(TARGET ${DEP_TARGET})
      get_target_property(_uni20_found_system_package ${DEP_TARGET} IMPORTED)
      if(_uni20_found_system_package)
        _uni20_check_existing_dependency_target("${DEP_NAME}" "${DEP_VERSION}" "${DEP_TARGET}")
      endif()
    endif()
  endif()

  if(_uni20_found_system_package)
    if(_uni20_existing_target)
      message(STATUS "Using existing ${DEP_NAME} target ${DEP_TARGET}")
    else()
      message(STATUS "Using system ${DEP_NAME}: ${${DEP_NAME}_DIR}")
    endif()

    set(${source_var} "system" CACHE STRING "Source type for ${DEP_NAME} (system or fetched)" FORCE)
    set(${target_var} ${DEP_TARGET} CACHE STRING "CMake imported target name for ${DEP_NAME}" FORCE)
    if(_uni20_existing_target)
      # Report the version of the target Uni20 links, not of a later lookup,
      # and leave it unset when that target has no recorded version.
      if(_uni20_existing_target_version)
        set(${version_var} ${_uni20_existing_target_version} CACHE STRING "Detected ${DEP_NAME} version" FORCE)
      else()
        unset(${version_var} CACHE)
      endif()
    elseif(DEFINED ${DEP_NAME}_VERSION)
      set(${version_var} ${${DEP_NAME}_VERSION} CACHE STRING "Detected ${DEP_NAME} version" FORCE)
    else()
      unset(${version_var} CACHE)
    endif()
    if(DEFINED ${DEP_NAME}_DIR)
      set(${dir_var} ${${DEP_NAME}_DIR} CACHE PATH "Install directory for ${DEP_NAME}" FORCE)
    endif()
    if(DEFINED ${DEP_NAME}_DIR)
      set(_uni20_detected_help "Found via ${${DEP_NAME}_DIR}")
    else()
      set(_uni20_detected_help "Found system installation")
    endif()
    set(${detected_var} "system" CACHE STRING "${_uni20_detected_help}" FORCE)

  else()
    if(COMMAND relax_warnings)
      relax_warnings(${DEP_TARGET})
    endif()

    set(help_text "Cloned from ${repo_info}")
    if(_uni20_system_probe_reason STREQUAL "insufficient-version")
      if(_uni20_system_candidate_config)
        set(help_text
          "Cloned from ${repo_info}; system ${DEP_NAME} ${_uni20_system_candidate_version} at ${_uni20_system_candidate_config} is below required ${DEP_VERSION}")
      else()
        set(help_text
          "Cloned from ${repo_info}; system ${DEP_NAME} ${_uni20_system_candidate_version} is below required ${DEP_VERSION}")
      endif()
    elseif(_uni20_ignored_cached_dir AND NOT _uni20_ignored_cached_dir_is_expected_fetch_source)
      set(help_text
        "Cloned from ${repo_info}; ignored cached local ${DEP_NAME}_DIR=${_uni20_ignored_cached_dir}")
    endif()

    set(${source_var} "fetched" CACHE STRING "Source type for ${DEP_NAME} (system or fetched)" FORCE)
    set(${target_var} ${DEP_TARGET} CACHE STRING "CMake imported target name for ${DEP_NAME}" FORCE)
    set(${version_var} ${DEP_VERSION} CACHE STRING "Requested version for ${DEP_NAME}" FORCE)
    set(${detected_var} "fetched" CACHE STRING "${help_text}" FORCE)
  endif()
endfunction()
