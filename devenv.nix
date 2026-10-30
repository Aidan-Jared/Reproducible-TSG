{ pkgs, lib, config, ... }:

let
  runtimeLibs = with pkgs; [
    zlib
    stdenv.cc.cc.lib    # libstdc++ for numpy/jaxlib wheels
  ];
in
{
  # languages.python = {
  #   enable = true;
  #   # version = "3.12";
  #   uv = {
  #     enable = true;
  #     sync.enable = true;    # `uv sync` on shell entry; creates/activates .venv
  #   };
  # };

  packages = with pkgs; [
    zlib
    zlib.dev        # headers + pkg-config for building C extensions
    pkg-config
    gcc
  ];

  env = {
    # Use the Nix-provided Python; uv's downloaded interpreters are
    # unpatched and often break on NixOS
    # UV_MANAGED_PYTHON = lib.mkForce "1";
    # UV_PYTHON_DOWNLOADS = lib.mkForce "automatic";    # UV_PROJECT_ENVIRONMENT = ".venv";
    LD_LIBRARY_PATH =
      "${lib.makeLibraryPath runtimeLibs}:/run/opengl-driver/lib";

    XLA_PYTHON_CLIENT_PREALLOCATE = "false";
  };

  enterShell = ''
    uv run python -c "import jax; print('JAX devices:', jax.devices())" 2>/dev/null || true
  '';
}
