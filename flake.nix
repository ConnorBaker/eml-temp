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
        let
          cakeLpr = pkgs.stdenv.mkDerivation {
            pname = "cake-lpr";
            version = "unstable-2026-05-26";

            src = pkgs.fetchFromGitHub {
              owner = "tanyongkiam";
              repo = "cake_lpr";
              rev = "a4323b203cc9ecd584ba7da9e3fff08135a09d5f";
              sha256 = "08cl541lqgf6b3ajmcnm9i9zmjmh75kknklf8i51a73rzkh8b6qx";
            };

            dontConfigure = true;

            buildPhase = ''
              runHook preBuild
              if [ "${pkgs.stdenv.hostPlatform.system}" = "aarch64-linux" ]; then
                $CC basis_ffi.c cake_lpr_arm8.S -o cake_lpr -std=c99
              else
                $CC -O2 basis_ffi.c cake_lpr.S -o cake_lpr -std=c99
              fi
              runHook postBuild
            '';

            installPhase = ''
              runHook preInstall
              install -Dm755 cake_lpr "$out/bin/cake_lpr"
              install -Dm644 LICENSE "$out/share/licenses/cake-lpr/LICENSE"
              runHook postInstall
            '';

            meta = with pkgs.lib; {
              description = "CakeML-verified LRAT/LPR proof checker";
              homepage = "https://github.com/tanyongkiam/cake_lpr";
              license = licenses.bsd3;
              mainProgram = "cake_lpr";
              platforms = platforms.linux;
            };
          };
          fratRs = pkgs.rustPlatform.buildRustPackage {
            pname = "frat-rs";
            version = "unstable-2026-05-25";

            src = pkgs.fetchFromGitHub {
              owner = "digama0";
              repo = "frat";
              rev = "aa18581497830b49a6ab6cbc9e0dc778c14885b5";
              sha256 = "06kk8rm29h1vpzkgwyvqn8jp9ssj1ij3zzhv8k811vf1abacqdwv";
            };

            postPatch = ''
              cp ${./nix/frat-rs-Cargo.lock} Cargo.lock
            '';

            cargoLock = {
              lockFile = ./nix/frat-rs-Cargo.lock;
            };

            meta = {
              description = "FRAT proof processing and DRAT-to-LRAT elaboration toolchain";
              homepage = "https://github.com/digama0/frat";
              mainProgram = "frat-rs";
              platforms = pkgs.lib.platforms.linux;
            };
          };
          veriPb = pkgs.rustPlatform.buildRustPackage rec {
            pname = "veripb";
            version = "3.0.2";

            src = pkgs.fetchCrate {
              inherit pname version;
              hash = "sha256-D1gq8ZsZDfD7Vt0auvQcgi22Dalt/wQqRj8Ze0gSJUI=";
            };

            cargoHash = "sha256-oOGVp+UEDvryEDn1hLwp+0ykquoJeKi5uCKybcCZl5E=";

            meta = with pkgs.lib; {
              description = "Pseudo-Boolean proof checker";
              homepage = "https://gitlab.com/MIAOresearch/software/VeriPB";
              license = with licenses; [
                asl20
                mit
              ];
              mainProgram = "veripb";
              platforms = platforms.linux;
            };
          };
          cakePb = pkgs.stdenv.mkDerivation {
            pname = "cake-pb";
            version = "unstable-2026-05-25";

            src = pkgs.fetchzip {
              url = "https://gitlab.com/MIAOresearch/software/CakePB/-/archive/904eed45e2cbe9ac26000475bbdd2f99bcbdaad8/CakePB-904eed45e2cbe9ac26000475bbdd2f99bcbdaad8.tar.gz";
              sha256 = "06smx22y52vkn40y288rcqhxps8l4m3hi9p20qwlbfji9gxbjj8j";
            };

            dontConfigure = true;
            hardeningDisable = [ "fortify" ];

            buildPhase = ''
              runHook preBuild
              if [ "${pkgs.stdenv.hostPlatform.system}" = "aarch64-linux" ]; then
                $CC basis_ffi.c cake_pb_arm8.S -o cake_pb -std=c99
                (cd cnf && $CC ../basis_ffi.c cake_pb_cnf_arm8.S -o cake_pb_cnf -std=c99)
                (cd cnf && $CC ../basis_ffi.c cake_pb_wcnf_arm8.S -o cake_pb_wcnf -std=c99)
              else
                $CC -O2 basis_ffi.c cake_pb.S -o cake_pb -std=c99
                (cd cnf && $CC -O2 ../basis_ffi.c cake_pb_cnf.S -o cake_pb_cnf -std=c99)
                (cd cnf && $CC -O2 ../basis_ffi.c cake_pb_wcnf.S -o cake_pb_wcnf -std=c99)
              fi
              runHook postBuild
            '';

            installPhase = ''
              runHook preInstall
              install -Dm755 cake_pb "$out/bin/cake_pb"
              install -Dm755 cnf/cake_pb_cnf "$out/bin/cake_pb_cnf"
              install -Dm755 cnf/cake_pb_wcnf "$out/bin/cake_pb_wcnf"
              install -Dm644 COPYING "$out/share/licenses/cake-pb/COPYING"
              runHook postInstall
            '';

            meta = with pkgs.lib; {
              description = "CakeML-verified pseudo-Boolean proof checkers";
              homepage = "https://gitlab.com/MIAOresearch/software/CakePB";
              license = licenses.gpl3Only;
              platforms = platforms.linux;
            };
          };
          grat = pkgs.stdenv.mkDerivation {
            pname = "grat";
            version = "1.3.3";

            gratgenSrc = pkgs.fetchzip {
              url = "https://www21.in.tum.de/~lammich/grat/gratgen.tgz";
              sha256 = "04zdgj2d3vmbw4gdyclf654asywz597gdq0n86zg54n74j9zdwa8";
            };

            gratchkSrc = pkgs.fetchzip {
              url = "https://www21.in.tum.de/~lammich/grat/gratchk-sml.tgz";
              sha256 = "07dqmiwl6nalidikn5pvibmxynkcqqabj7l7d6sjy2jf51ym7yj5";
            };

            nativeBuildInputs = [ pkgs.mlton ];
            buildInputs = [ pkgs.boost ];

            dontUnpack = true;

            buildPhase = ''
              runHook preBuild
              cp -R "$gratgenSrc" gratgen
              cp -R "$gratchkSrc" gratchk
              chmod -R u+w gratgen gratchk
              $CXX -O3 -DNDEBUG -DBOOST_TIMER_ENABLE_DEPRECATED -std=c++11 -pthread \
                -I${pkgs.boost.dev}/include \
                -o gratgen/gratgen gratgen/gratgen.cpp
              make -C gratchk
              runHook postBuild
            '';

            installPhase = ''
              runHook preInstall
              install -Dm755 gratgen/gratgen "$out/bin/gratgen"
              install -Dm755 gratchk/gratchk "$out/bin/gratchk"
              runHook postInstall
            '';

            meta = with pkgs.lib; {
              description = "GRAT DRAT-to-GRAT generator and verified SAT proof checker";
              homepage = "https://www21.in.tum.de/~lammich/grat/";
              license = licenses.bsd3;
              platforms = platforms.linux;
            };
          };
        in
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
          packages = {
            cake-lpr = cakeLpr;
            cake-pb = cakePb;
            frat-rs = fratRs;
            inherit grat;
            veripb = veriPb;
          };

          devShells.default = pkgs.mkShell {
            inputsFrom = [ config.pre-commit.devShell ];
            packages = [
              pkgs.cargo
              pkgs.rustc
              pkgs.rustfmt
              pkgs.gcc
              pkgs.drat-trim
              pkgs.cadical
              pkgs.kissat
              pkgs.cryptominisat
              cakeLpr
              cakePb
              fratRs
              grat
              veriPb
              pkgs.llvmPackages_latest.clang
              (pkgs.python3.withPackages (pythonPackages: [
                pythonPackages.sympy
              ]))
              pkgs.racket # for extracting Herbie rules
              pkgs.valgrind # for gungraun benchmarking (callgrind, cachegrind, DHAT)
              # pkgs.kcachegrind — removed from nixpkgs (KDE Gear 5 EOL)
              # Use `callgrind_annotate` from valgrind for text-based analysis
            ];
            env.LIBCLANG_PATH = "${pkgs.llvmPackages_latest.libclang.lib}/lib";
            env.LD_LIBRARY_PATH = "${pkgs.llvmPackages_latest.libclang.lib}/lib:${pkgs.stdenv.cc.cc.lib}/lib";
          };

          # Shell with CUDA for GPU math function analysis + Rust toolchain
          devShells.cuda = pkgs.mkShell {
            inputsFrom = [ config.pre-commit.devShell ];
            packages = [
              pkgs.cargo
              pkgs.rustc
              pkgs.rustfmt
              pkgs.gcc
              pkgs.drat-trim
              pkgs.cadical
              pkgs.kissat
              pkgs.cryptominisat
              cakeLpr
              cakePb
              fratRs
              grat
              veriPb
              (pkgs.python3.withPackages (pythonPackages: [
                pythonPackages.sympy
              ]))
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
            env.LIBCLANG_PATH = "${pkgs.llvmPackages_latest.libclang.lib}/lib";
            env.LD_LIBRARY_PATH = "${pkgs.llvmPackages_latest.libclang.lib}/lib:${pkgs.stdenv.cc.cc.lib}/lib:/run/opengl-driver/lib";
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
            settings.excludes = [
              ".direnv/**"
              "result"
              "result-*"
              "target/**"
              "target-audit/**"
            ];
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
