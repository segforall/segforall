"""Deixa 'import v4_common...' funcionar ao rodar pytest da raiz do repositorio."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
