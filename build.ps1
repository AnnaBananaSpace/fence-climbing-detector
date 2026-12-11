param (
    [string]$QtKit = 'C:/Qt/6.12.0/mingw_64',
    [string]$Compiler = 'C:/Qt/Tools/mingw1310_64/bin',
    [string]$CMake = 'C:/Qt/Tools/CMake_64/bin/cmake.exe',
    [string]$Ninja = 'C:/Qt/Tools/Ninja/ninja.exe'
)
$ErrorActionPreference = 'Stop'
$env:Path = "$Compiler;$QtKit/bin;$env:Path"
$src = Join-Path $PSScriptRoot 'cpp_qt_app'
$build = Join-Path $src 'build'
& $CMake -S $src -B $build -G Ninja "-DCMAKE_PREFIX_PATH=$QtKit" "-DCMAKE_CXX_COMPILER=$Compiler/g++.exe" "-DCMAKE_MAKE_PROGRAM=$Ninja" -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE) { throw 'CMake configure failed' }
& $CMake --build $build --parallel 4
if ($LASTEXITCODE) { throw 'Compile failed' }
& "$QtKit/bin/windeployqt.exe" --release --no-translations --no-system-d3d-compiler --no-system-dxc-compiler --no-opengl-sw "$build/ClimbTrainer.exe"
if ($LASTEXITCODE) { throw 'Qt runtime deployment failed' }
