# Quantitative Research Lab (IMC Prosperity & WorldQuant BRAIN/IQC)

Modular Python research and backtesting environment for **IMC Prosperity** algorithmic market-making/statistical arbitrage and **WorldQuant BRAIN / International Quant Championship (IQC)** cross-sectional equity alpha modeling.

---

## Structure

    quant-research-lab/
    ├── prosperity/
    │   ├── engine.py          # L1/L2 order-book matching simulator (aggressive + passive fills)
    │   └── strategies.py      # Avellaneda-Stoikov market maker & cointegrated pairs z-score arb
    ├── worldquant/
    │   └── alpha_sim.py       # Vectorized cross-sectional rank, sector neutralization & linear decay sim
    └── tests/
        └── test_research_lab.py

---

## Setup & Test

    python3 -m venv .venv
    source .venv/bin/activate
    pip install numpy pandas scipy pytest
    pytest -v
