{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = [
    (pkgs.python3.withPackages (ps: with ps; [
      torch
      numpy
      scipy
      librosa
      soundfile
    ]))
    pkgs.ffmpeg
  ];
}
