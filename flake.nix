{
  inputs = {
    flake-parts = {
      inputs.nixpkgs-lib.follows = "nixpkgs";
      url = "github:hercules-ci/flake-parts";
    };
    nixpkgs.url = "github:nixos/nixpkgs";
    git-hooks-nix = {
      inputs.nixpkgs.follows = "nixpkgs";
      url = "github:cachix/git-hooks.nix";
    };
    treefmt-nix = {
      inputs.nixpkgs.follows = "nixpkgs";
      url = "github:numtide/treefmt-nix";
    };
  };

  outputs =
    inputs:
    inputs.flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [
        "aarch64-linux"
        "x86_64-linux"
      ];

      imports = [
        inputs.treefmt-nix.flakeModule
        inputs.git-hooks-nix.flakeModule
      ];

      perSystem =
        {
          config,
          pkgs,
          system,
          ...
        }:
        {
          _module.args.pkgs = import inputs.nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              cudaSupport = true;
              cudaCapabilities = [ "8.9" ];
            };
            overlays = [
              (final: _prev: {
                cudaPackages = final.cudaPackages_13_2;
              })
            ];
          };

          legacyPackages = pkgs;

          devShells.default = pkgs.mkShell {
            inputsFrom = [ config.pre-commit.devShell ];
            packages = [
              pkgs.cargo
              pkgs.rustc
              pkgs.gcc
              pkgs.racket # for extracting Herbie rules
              pkgs.valgrind # for gungraun benchmarking (callgrind, cachegrind, DHAT)
              # pkgs.kcachegrind — removed from nixpkgs (KDE Gear 5 EOL)
              # Use `callgrind_annotate` from valgrind for text-based analysis
            ];
          };

          # Shell with CUDA for GPU math function analysis + Rust toolchain
          devShells.cuda = pkgs.mkShell {
            inputsFrom = [ config.pre-commit.devShell ];
            packages = [
              pkgs.cargo
              pkgs.rustc
              pkgs.gcc
              pkgs.cudaPackages.cuda_nvcc
              pkgs.cudaPackages.cuda_cudart
              pkgs.cudaPackages.cuda_cccl
              pkgs.cudaPackages.cuda_cuobjdump
              pkgs.cudaPackages.cuda_nvdisasm
              pkgs.cudaPackages.cuda_sanitizer_api
              pkgs.cudaPackages.nsight_compute
              pkgs.cudaPackages.libcurand
              pkgs.llvmPackages_latest.clang
            ];
            # libcuda.so (NVIDIA driver) lives in the OpenGL driver runpath on NixOS
            env.LD_LIBRARY_PATH = "/run/opengl-driver/lib";
            # CUDA_PATH for clang's --cuda-path (needs bin/ptxas and include/)
            shellHook = ''
              export CUDA_PATH="${pkgs.cudaPackages.cuda_nvcc}"
            '';
          };

          pre-commit.settings.hooks = {
            # Formatter checks
            treefmt = {
              enable = true;
              package = config.treefmt.build.wrapper;
            };

            # Nix checks
            deadnix.enable = true;
            nil.enable = true;
            statix.enable = true;
          };

          treefmt = {
            projectRootFile = "flake.nix";
            programs = {
              # Nix
              nixfmt.enable = true;

              # Rust
              rustfmt.enable = true;

              # C
              clang-format.enable = true;
            };
          };
        };
    };
}
