{ mkShell
, pkgs
, ...
}:
let
  mymake =
    pkgs.writeShellScriptBin "mk"
      ''
        TARGET=$1

        if [ "$TARGET" = "main" ]; then
          echo "Building target 'main' from main.cpp and kernel.cu..."

          SOURCES="main.cpp kernel.cu"
          COMPILER="nvcc"

          FLAGS="-g -G --std=c++20"

          OUTPUT="main"
          shift
          $COMPILER $FLAGS $SOURCES -o $OUTPUT $@

        else
          echo "Error: This project's build script is set up to build the 'main' target."
          echo "Please run 'mk main'."
          exit 1
        fi
      '';
in
mkShell {
  packages = with pkgs; [
    cudaPackages.cudatoolkit
    cudaPackages.cuda_gdb
    cudaPackages.cudnn
    cudaPackages.cuda_cudart

    gnumake
    cmake
    clang-tools

    llvmPackages_latest.lldb
    gdb

    mymake
  ];

  shellHook = ''
    echo "🔨 C++/CUDA DevShell Ready!"
 
    export LD_LIBRARY_PATH=${pkgs.cudaPackages.cudatoolkit}/lib64:${pkgs.linuxPackages.nvidia_x11}/lib:$LD_LIBRARY_PATH
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH"

    export CUDA_PATH=${pkgs.cudaPackages.cudatoolkit}
    export EXTRA_LDFLAGS="-L${pkgs.linuxPackages.nvidia_x11}/lib"
    export EXTRA_CCFLAGS="-I/usr/include"

    cat > .clangd <<EOF
    CompileFlags:
      Add:
        - --std=c++20
        - -I${pkgs.cudaPackages.cudatoolkit}/include
        - --cuda-path=${pkgs.cudaPackages.cudatoolkit}
    EOF
  '';
}
