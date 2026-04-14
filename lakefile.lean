import Lake
open Lake DSL

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "v4.29.0"

package emlOptimizer where
  leanOptions := #[
    ⟨`autoImplicit, false⟩,
    ⟨`linter.unusedVariables, true⟩,
    ⟨`linter.unusedVariables.funArgs, true⟩,
    ⟨`linter.unusedVariables.patternVars, true⟩,
    ⟨`linter.unusedSectionVars, true⟩
  ]

/-- Collect `-isystem` paths from `NIX_CFLAGS_COMPILE` plus the local `ffi/`
    include directory. -/
private def ffiExtraArgs (ffiDir : System.FilePath) : IO (Array String) := do
  let mut args : Array String := #["-I", ffiDir.toString]
  if let some nixFlags ← IO.getEnv "NIX_CFLAGS_COMPILE" then
    for flag in nixFlags.splitOn " " do
      if !flag.isEmpty then
        args := args.push flag
  return args

-- FFI C objects

target ffi_handle.o pkg : System.FilePath := do
  let oFile := pkg.irDir / "ffi" / "handle.o"
  let srcJob ← inputTextFile (pkg.dir / "ffi" / "handle.c")
  let _hdrJob ← inputTextFile (pkg.dir / "ffi" / "handle.h")
  let extraArgs ← ffiExtraArgs (pkg.dir / "ffi")
  buildO oFile srcJob (weakArgs := extraArgs)

target ffi_egglog_shim.o pkg : System.FilePath := do
  let oFile := pkg.irDir / "ffi" / "egglog_shim.o"
  let srcJob ← inputTextFile (pkg.dir / "ffi" / "egglog_shim.c")
  let _hdrJob ← inputTextFile (pkg.dir / "ffi" / "egglog_shim.h")
  let extraArgs ← ffiExtraArgs (pkg.dir / "ffi")
  buildO oFile srcJob (weakArgs := extraArgs)

target ffi_egglog_rust.a pkg : System.FilePath := do
  let crateDir := pkg.dir / "ffi" / "egglog-rust"
  let cargoTomlJob ← inputTextFile (crateDir / "Cargo.toml")
  let libRsJob ← inputTextFile (crateDir / "src" / "lib.rs")
  let libFile := pkg.staticLibDir / nameToStaticLib "egglog_shim"
  (Job.collectArray #[cargoTomlJob, libRsJob] "egglog-rust-src").mapM fun _ => do
    let builtLib := crateDir / "target" / "release" / nameToStaticLib "egglog_shim"
    let art ← buildArtifactUnlessUpToDate libFile (ext := "a") (restore := true) do
      proc {
        cmd := "cargo"
        args := #["build", "--manifest-path", (crateDir / "Cargo.toml").toString, "--release"]
        cwd := crateDir.toString
      }
      proc {
        cmd := "cp"
        args := #[builtLib.toString, libFile.toString]
      }
    return art.path

extern_lib libleanffi pkg := do
  let handleJob ← fetch (pkg.target ``ffi_handle.o)
  let egglogShimJob ← fetch (pkg.target ``ffi_egglog_shim.o)
  let libFile := pkg.staticLibDir / nameToStaticLib "leanffi"
  buildStaticLib libFile #[handleJob, egglogShimJob]

extern_lib libegglog_shim pkg := do
  fetch (pkg.target ``ffi_egglog_rust.a)

@[default_target]
lean_lib EmlOptimizer where
  srcDir := "lib"

lean_exe emlSmoke where
  root := `EmlSmoke
  srcDir := "test"
  moreLinkArgs := #["-lstdc++"]

lean_exe emlConfigTest where
  root := `EmlConfigTest
  srcDir := "test"
  moreLinkArgs := #["-lstdc++"]

lean_exe emlTermEncTest where
  root := `EmlTermEncTest
  srcDir := "test"
  moreLinkArgs := #["-lstdc++"]

lean_exe emlAddInspect where
  root := `EmlAddInspect
  srcDir := "test"
  moreLinkArgs := #["-lstdc++"]

lean_exe emlSaturationTest where
  root := `EmlSaturationTest
  srcDir := "test"
  moreLinkArgs := #["-lstdc++"]

lean_exe emlLongRun where
  root := `EmlLongRun
  srcDir := "test"
  moreLinkArgs := #["-lstdc++"]

lean_exe emlEnumerate where
  root := `EmlEnumerate
  srcDir := "test"
  moreLinkArgs := #["-lstdc++"]
