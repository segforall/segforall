"""Confere se o Python local tem os modulos que os scripts do v4_common importam. Nao instala nada.

Uso: python -m v4_common.ambiente   (codigo de saida 1 se faltar algum modulo)
torch, nnunetv2 e pycocotools so sao usados no Colab e nao sao conferidos aqui."""
import importlib.util
import os
import shlex
import sys

MODULOS = ("numpy", "scipy", "SimpleITK", "PIL")
PIP_NOME = {"PIL": "Pillow"}
VENV_PADRAO = "~/.segforall-venv"


def faltando(modulos=MODULOS) -> list[str]:
    return [m for m in modulos if importlib.util.find_spec(m) is None]


def pip_comando(faltantes: list[str]) -> str:
    nomes = sorted(PIP_NOME.get(m, m) for m in faltantes)
    return f"{shlex.quote(sys.executable)} -m pip install {' '.join(nomes)}"


def em_venv() -> bool:
    return sys.prefix != sys.base_prefix


def main() -> int:
    print(f"Python {sys.version.split()[0]} em {sys.executable}")
    falta = faltando()
    for m in MODULOS:
        print(f"  {'FALTA' if m in falta else 'ok   '} {m}")
    if not falta:
        print("Ambiente completo.")
        return 0
    print("Para instalar, com o seu aval:")
    if em_venv():
        print(f"  {pip_comando(falta)}")
    else:
        # o Python do sistema pode recusar pip install (Homebrew, PEP 668): use um ambiente virtual
        venv = os.path.expanduser(VENV_PADRAO)
        py = shlex.quote(os.path.join(venv, "bin", "python"))
        nomes = " ".join(sorted(PIP_NOME.get(m, m) for m in falta))
        print(f"  {shlex.quote(sys.executable)} -m venv {shlex.quote(venv)}")
        print(f"  {py} -m pip install {nomes}")
        print(f"Depois use {py} no lugar de python3 em todos os comandos da skill.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
