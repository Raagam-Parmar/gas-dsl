{
  description = "GAS-DSL: Gather-Apply-Scatter EDSL and PTX compiler for GPU graph analytics";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        ocamlPackages = pkgs.ocamlPackages;
      in
      {
        packages.default = ocamlPackages.buildDunePackage {
          pname = "gas-dsl";
          version = "0.1.0";
          duneVersion = "3";
          src = ./.;

          propagatedBuildInputs = with ocamlPackages; [
            fmt
          ];

          meta = with pkgs.lib; {
            description = "Gather-Apply-Scatter EDSL and PTX compiler for GPU graph analytics";
            license = licenses.mit;
            mainProgram = "gas-dsl";
          };
        };

        apps.default = flake-utils.lib.mkApp {
          drv = self.packages.${system}.default;
        };

        devShells.default = pkgs.mkShell {
          inputsFrom = [ self.packages.${system}.default ];
          packages = with ocamlPackages; [
            odoc
            ocaml-lsp
            ocamlformat
          ];
        };
      });
}
