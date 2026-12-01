"""Extrai a curva GR de cada poço (DLIS) para o cache em data/processed/curves.

Uso (a partir da raiz do projeto):
    python scripts/extrair_curvas.py            # extrai só o que ainda não está em cache
    python scripts/extrair_curvas.py --overwrite
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gr_latent import config  # noqa: E402
from gr_latent.dataset import extract_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dlis-dir", type=Path, default=config.DLIS_DIR)
    parser.add_argument("--overwrite", action="store_true", help="reextrai poços que já estão em cache")
    args = parser.parse_args()

    summary = extract_all(args.dlis_dir, config.CACHE_DIR, config.SUMMARY_CSV, overwrite=args.overwrite)
    ok = sum(r["status"] == "ok" for r in summary)
    print(f"\n{ok}/{len(summary)} poços extraídos. Resumo em {config.SUMMARY_CSV}")


if __name__ == "__main__":
    main()
