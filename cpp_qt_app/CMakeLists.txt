cmake_minimum_required(VERSION 3.21)
project(ClimbTrainer VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)

find_package(Qt6 REQUIRED COMPONENTS Widgets Core Gui Sql)

add_executable(ClimbTrainer WIN32
    src/main.cpp
    src/annotation_page.cpp
    src/annotation_page.h
    src/home_page.cpp
    src/home_page.h
    assets/home.qrc
    src/mainwindow.cpp
    src/history_page.cpp
    src/pyrunner.cpp
)

target_link_libraries(ClimbTrainer PRIVATE Qt6::Widgets Qt6::Core Qt6::Gui Qt6::Sql)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/sqldrivers")
add_custom_command(TARGET ClimbTrainer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ClimbTrainer>/sqldrivers"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Qt6::QSQLiteDriverPlugin>" "$<TARGET_FILE_DIR:ClimbTrainer>/sqldrivers")
