cmake_minimum_required(VERSION 3.24)
project(random_walk_dungeon LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Link the MinGW runtime statically so the .exe runs by double-clicking,
# without needing the compiler's bin folder on PATH.
if(MINGW)
  add_link_options(-static)
endif()

function(set_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /utf-8)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

# Game rules and generation. No graphics dependency, so tests stay headless.
add_library(dungeon_core STATIC
  src/world/Dungeon.cpp
  src/world/RandomWalkGenerator.cpp
  src/sim/Level.cpp
  src/sim/SafeRoute.cpp
  src/sim/LevelGenerator.cpp)
target_include_directories(dungeon_core PUBLIC src)
set_target_properties(dungeon_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_warnings(dungeon_core)

# Exact solver, reward shaping, greedy player, observations, batched env, and tabular Q-learning (headless).
add_library(dungeon_agent STATIC
  src/agent/Reward.cpp
  src/agent/ExactSolver.cpp
  src/agent/QLearning.cpp
  src/agent/GreedyPlayer.cpp
  src/agent/SafeMoves.cpp
  src/agent/Observation.cpp
  src/agent/BatchEnv.cpp
  src/agent/DestEnv.cpp
  src/agent/DestSearch.cpp)
target_include_directories(dungeon_agent PUBLIC src)
target_link_libraries(dungeon_agent PUBLIC dungeon_core)
set_target_properties(dungeon_agent PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_warnings(dungeon_agent)

# Shared C library for Python (ctypes) access to the batched environment.
add_library(dungeon_env SHARED src/agent/env_api.cpp)
target_compile_definitions(dungeon_env PRIVATE DUNGEON_ENV_EXPORTS)
target_include_directories(dungeon_env PUBLIC src)
target_link_libraries(dungeon_env PRIVATE dungeon_agent)
set_target_properties(dungeon_env PROPERTIES PREFIX "")
if(MINGW)
  target_link_options(dungeon_env PRIVATE -static -static-libgcc -static-libstdc++)
endif()
set_warnings(dungeon_env)

include(FetchContent)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(raylib
  URL https://github.com/raysan5/raylib/archive/02566453880e06bec97f5b8160fa6fe1e98397ca.tar.gz # 6.2
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SYSTEM)
FetchContent_MakeAvailable(raylib)

add_executable(dungeon WIN32
  src/main.cpp
  src/game/Game.cpp
  src/render/Text.cpp
  src/render/Icons.cpp
  src/render/MapView.cpp
  src/render/Hud.cpp)
target_link_libraries(dungeon PRIVATE dungeon_core raylib)
if(MSVC)
  target_link_options(dungeon PRIVATE /ENTRY:mainCRTStartup)
endif()
set_warnings(dungeon)

enable_testing()
add_executable(dungeon_tests tests/DungeonTests.cpp)
target_link_libraries(dungeon_tests PRIVATE dungeon_core)
set_warnings(dungeon_tests)
add_test(NAME dungeon_tests COMMAND dungeon_tests)

add_executable(agent_tests tests/AgentTests.cpp)
target_link_libraries(agent_tests PRIVATE dungeon_agent)
set_warnings(agent_tests)
add_test(NAME agent_tests COMMAND agent_tests)

add_executable(env_tests tests/EnvTests.cpp)
target_link_libraries(env_tests PRIVATE dungeon_agent)
set_warnings(env_tests)
add_test(NAME env_tests COMMAND env_tests)

add_executable(dest_tests tests/DestTests.cpp)
target_link_libraries(dest_tests PRIVATE dungeon_agent)
set_warnings(dest_tests)
add_test(NAME dest_tests COMMAND dest_tests)

add_executable(search_tests tests/SearchTests.cpp)
target_link_libraries(search_tests PRIVATE dungeon_agent)
set_warnings(search_tests)
add_test(NAME search_tests COMMAND search_tests)

add_executable(dungeon_tiny_benchmark src/tools/TinyBenchmark.cpp)
target_link_libraries(dungeon_tiny_benchmark PRIVATE dungeon_agent)
set_warnings(dungeon_tiny_benchmark)
