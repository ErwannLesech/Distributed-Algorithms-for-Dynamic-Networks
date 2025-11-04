# Distributed Algorithms for Dynamic Networks: LEACH and LEACH-C

## 📋 Project Overview

This project implements and analyzes two clustering protocols for Wireless Sensor Networks (WSNs): **LEACH** (Low-Energy Adaptive Clustering Hierarchy) and **LEACH-C** (LEACH-Centralized) in both static and dynamic network environments. The simulation focuses on a cattle monitoring scenario where sensor nodes attached to cattle move randomly across a field.

### 🎯 Objectives

- Implement LEACH and LEACH-C protocols for energy-efficient data collection
- Compare performance in static vs dynamic network environments
- Analyze energy consumption patterns and network longevity
- Evaluate load balancing and network stability metrics

### 🐄 Use Case: Smart Cattle Monitoring

The project simulates a smart agriculture scenario where:
- Sensor nodes are attached to cattle in a 100m × 100m field
- A Base Station (BS) is positioned at coordinates (0, -100)
- Cattle move randomly, creating a dynamic network topology
- Sensors monitor location, health, and environmental conditions

## 🏗️ Architecture

### Energy Model

The simulation uses a realistic energy model based on LEACH specifications:

```python
# Energy constants (Joules)
E_ELEC = 50e-9      # Energy per bit for transmission/reception
E_FS = 10e-12       # Free-space model energy for short distances  
E_MP = 0.0013e-12   # Multi-path fading model energy for long distances
E_DA = 5e-9         # Data aggregation energy
```

**Transmission Energy:**
- For d ≤ d₀: E_TX = E_ELEC × l + E_FS × l × d²
- For d > d₀: E_TX = E_ELEC × l + E_MP × l × d⁴

**Reception Energy:** E_RX = E_ELEC × l

### Network Protocols

#### LEACH (Distributed)
- Nodes randomly elect themselves as Cluster Heads (CHs)
- Probability-based selection with energy consideration
- Distributed cluster formation and data aggregation

#### LEACH-C (Centralized)
- Base Station centrally selects optimal CHs
- Uses simulated annealing for optimal cluster formation
- Energy-aware CH selection based on remaining energy

## 📁 Project Structure

```
├── README.md                   # This file
├── requirements.txt           # Python dependencies
├── common.py                  # Shared classes and utilities
├── static_leach.py           # LEACH implementation for static networks
├── dynamic_leach.py          # LEACH implementation for dynamic networks  
├── static_leach_c.py         # LEACH-C implementation for static networks
├── dynamic_leach_c.py        # LEACH-C implementation for dynamic networks
├── run_simulations.py        # Main simulation runner and comparison
└── Projet_Algo_Rep.ipynb     # Original Jupyter notebook
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Required packages (see requirements.txt)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/ErwannLesech/Distributed-Algorithms-for-Dynamic-Networks.git
cd Distributed-Algorithms-for-Dynamic-Networks
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running Simulations

Execute all simulation scenarios:
```bash
python run_simulations.py
```

Run specific protocols:
```bash
# Static LEACH
python static_leach.py

# Dynamic LEACH  
python dynamic_leach.py

# Static LEACH-C
python static_leach_c.py

# Dynamic LEACH-C
python dynamic_leach_c.py
```

## 📊 Simulation Scenarios

The project evaluates protocols under different configurations:

| Packet Size (l) | Activity Prob (p) | Nodes (n) | Description |
|-----------------|-------------------|-----------|-------------|
| 2000 bits | 0.05 | 100 | Low activity, small network |
| 2000 bits | 0.5 | 100 | Medium activity, small network |
| 2000 bits | 0.95 | 100 | High activity, small network |
| 4000 bits | 0.05 | 100 | Low activity, larger packets |
| 4000 bits | 0.05 | 200 | Low activity, large network |
| 4000 bits | 0.1 | 200 | Medium activity, large network |

## 📈 Performance Metrics

### Network Longevity
- **First Dead Node (FDN)**: Round when first node depletes energy
- **Last Dead Node (LDN)**: Round when network becomes non-functional
- **Alive/Dead Node Count**: Operational nodes per round

### Communication Efficiency  
- **First Muted Round (FMR)**: First round with no active CHs
- **Muted Rounds**: Total rounds without communication
- **Packets to CH/BS**: Data flow through network hierarchy

### Energy Management
- **Remaining Energy**: Total network energy per round
- **Energy Distribution**: Per-node energy consumption patterns

### Load Balancing
- **Dynamic Load Balancing Index (DLBI)**: Measures load distribution among CHs
- **Relative Silence Period Index (RSPI)**: Network resilience metric

## 🔬 Key Findings

### Static vs Dynamic Networks
- **Static networks** typically show more predictable energy consumption
- **Dynamic networks** require adaptive clustering due to topology changes
- Mobility can improve load balancing but increases communication overhead

### LEACH vs LEACH-C
- **LEACH** is fully distributed but may create suboptimal clusters
- **LEACH-C** achieves better load balancing through centralized optimization
- **LEACH-C** has higher communication overhead to the base station

## 🛠️ Implementation Details

### Key Classes

- **`Node`**: Represents sensor nodes with energy management and mobility
- **`Sink`**: Base station for data collection and round coordination  
- **`Network`**: Manages node communication and energy calculations
- **`Metrics`**: Collects and analyzes performance data

### Simulation Framework

The project uses **SimPy** for discrete event simulation:
- Event-driven node behavior modeling
- Realistic timing and energy consumption
- Concurrent node operations and message passing

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is part of an academic assignment for EPITA. Please respect academic integrity guidelines.

## 📚 References

1. Smart Agriculture and IoT Applications
2. LEACH-C: Centralized LEACH Protocol  
3. LEACH: Low-Energy Adaptive Clustering Hierarchy Protocol

## 📧 Contact

**Project Author**: Erwann Lesech, Aymeric Le Riboter, Sofian Braighith, Djibril Traoré
**Course**: Distributed Algorithms for Dynamic Networks  
**Institution**: EPITA  
**Instructor**: lamine.diop@epita.fr

---

*This project demonstrates the application of distributed algorithms in real-world IoT scenarios, emphasizing energy efficiency and network longevity in dynamic environments.*