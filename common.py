"""
Common classes and utilities for LEACH and LEACH-C implementations.

This module contains shared data structures and helper classes used across
all LEACH protocol implementations (static/dynamic, LEACH/LEACH-C).

Author: Distributed Algorithms Project
Course: EPITA - Algo Reparti
Date: November 2025
"""

from __future__ import annotations
import numpy as np
from enum import StrEnum
from dataclasses import dataclass
from typing import List, Dict, Any


class State(StrEnum):
    """Node state enumeration."""
    ALIVE = "ALIVE"
    DEAD = "DEAD"


class MessageType(StrEnum):
    """Message type enumeration for network communication."""
    JOIN_MESSAGE = "Join Message"
    ADVERTISMENT = "Advertisement Message" 
    DATA = "Data Message"
    AGGREGATE = "Aggregate Message"
    ELECTION = "Election Message"
    ELECTION_RESULT = "Election Result Message"


@dataclass
class Message:
    """
    Message structure for network communication.
    
    Attributes:
        id: Sender node ID
        msg_type: Type of message (from MessageType enum)
        data: Message payload as dictionary
    """
    id: int
    msg_type: MessageType
    data: Dict[str, Any]


class Metrics:
    """
    Performance metrics collector for network simulation analysis.
    
    This class tracks various performance indicators including network longevity,
    energy consumption, load balancing, and communication efficiency.
    
    Attributes:
        dead_counts: Number of dead nodes per round
        alive_counts: Number of alive nodes per round  
        packets_to_ch: Packets sent to cluster heads per round
        packets_to_bs: Packets sent to base station per round
        remaining_energy: Total network energy per round
        dlbi: Dynamic Load Balancing Index per round
        muted_rounds: Total number of muted rounds
        fmr: First Muted Round
        fdn: First Dead Node round
        ldn: Last Dead Node round
        rspi: Relative Silence Period Index
    """
    
    def __init__(self, max_rounds: int, N: int):
        """
        Initialize metrics collector.
        
        Args:
            max_rounds: Maximum simulation rounds
            N: Total number of nodes in network
        """
        self.max_rounds = max_rounds
        self.N = N
        
        # Initialize metric arrays
        self.dead_counts = [N for _ in range(max_rounds)]
        self.alive_counts = [0 for _ in range(max_rounds)]
        self.packets_to_ch = [0 for _ in range(max_rounds)]
        self.packets_to_bs = [0 for _ in range(max_rounds)]
        self.remaining_energy = [0.0 for _ in range(max_rounds)]
        self.dlbi = []
        
        # Key performance indicators
        self.muted_rounds = 0
        self.fmr = -1  # First Muted Round
        self.fdn = -1  # First Dead Node
        self.ldn = -1  # Last Dead Node
        self.rspi = 0.0  # Relative Silence Period Index

    def collect(
        self,
        round_num: int,
        dead_count: int,
        alive_count: int,
        packets_to_ch: int,
        packets_to_bs: int,
        remaining_energy: float,
        dlbi_r: float,
    ):
        """
        Collect metrics for a specific round.
        
        Args:
            round_num: Current round number (1-indexed)
            dead_count: Number of dead nodes this round
            alive_count: Number of alive nodes this round
            packets_to_ch: Total packets sent to cluster heads
            packets_to_bs: Total packets sent to base station
            remaining_energy: Total remaining energy in network
            dlbi_r: Dynamic Load Balancing Index for this round
        """
        idx = round_num - 1  # Convert to 0-indexed
        self.dead_counts[idx] = dead_count
        self.alive_counts[idx] = alive_count
        self.packets_to_ch[idx] = packets_to_ch
        self.packets_to_bs[idx] = packets_to_bs
        self.remaining_energy[idx] = remaining_energy
        self.dlbi.append(dlbi_r)

    def set_fmr(self, fmr: int):
        """
        Set First Muted Round.
        
        Args:
            fmr: Round number when first muted round occurred
        """
        self.muted_rounds += 1
        if self.fmr == -1:
            self.fmr = fmr

    def set_fdn(self, fdn: int):
        """
        Set First Dead Node round.
        
        Args:
            fdn: Round number when first node died
        """
        if self.fdn == -1:
            self.fdn = fdn

    def set_ldn(self, ldn: int):
        """
        Set Last Dead Node round.
        
        Args:
            ldn: Round number when last node died
        """
        if self.ldn == -1:
            self.ldn = ldn

    def set_rspi(self):
        """
        Calculate Relative Silence Period Index (RSPI).
        
        RSPI measures network resilience by considering both the time to first
        muted round and the overall network lifetime. Uses harmonic mean for
        balanced evaluation of both factors.
        """
        if self.fmr == -1 or self.ldn == -1:
            self.rspi = 0.0
            return
            
        # Normalize by maximum rounds
        ttfmr = 1 - self.fmr / self.max_rounds  # Time to first muted round
        ttldn = 1 - self.ldn / self.max_rounds  # Time to last dead node
        
        # Harmonic mean for balanced evaluation
        if ttfmr + ttldn > 0:
            self.rspi = 2 * (ttfmr * ttldn) / (ttfmr + ttldn)
        else:
            self.rspi = 0.0

    def get_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive metrics summary.
        
        Returns:
            Dictionary containing all key performance metrics
        """
        # Calculate average DLBI
        avg_dlbi = np.mean(self.dlbi) if self.dlbi else 0.0
        
        return {
            'first_muted_round': self.fmr,
            'total_muted_rounds': self.muted_rounds,
            'first_dead_node': self.fdn,
            'last_dead_node': self.ldn,
            'max_rounds': self.max_rounds,
            'average_dlbi': avg_dlbi,
            'rspi': self.rspi,
            'final_alive_count': self.alive_counts[-1] if self.alive_counts else 0,
            'final_energy': self.remaining_energy[-1] if self.remaining_energy else 0.0
        }

    def print_summary(self, protocol_name: str, scenario_params: tuple):
        """
        Print formatted metrics summary.
        
        Args:
            protocol_name: Name of the protocol (e.g., "LEACH", "LEACH-C")
            scenario_params: Tuple of (packet_size, activity_prob, num_nodes)
        """
        packet_size, activity_prob, num_nodes = scenario_params
        
        print(f"\n{'='*60}")
        print(f"Results for {protocol_name}")
        print(f"Parameters: l={packet_size}, p={activity_prob}, n={num_nodes}")
        print(f"{'='*60}")
        
        summary = self.get_summary()
        
        print(f"Network Longevity:")
        print(f"  First Dead Node (FDN): {summary['first_dead_node']}")
        print(f"  Last Dead Node (LDN): {summary['last_dead_node']}")
        print(f"  Max Rounds: {summary['max_rounds']}")
        
        print(f"\nCommunication Efficiency:")
        print(f"  First Muted Round (FMR): {summary['first_muted_round']}")
        print(f"  Total Muted Rounds: {summary['total_muted_rounds']}")
        
        print(f"\nLoad Balancing & Performance:")
        print(f"  Average DLBI: {summary['average_dlbi']:.4f}")
        print(f"  RSPI: {summary['rspi']:.4f}")
        
        print(f"\nFinal State:")
        print(f"  Alive Nodes: {summary['final_alive_count']}")
        print(f"  Remaining Energy: {summary['final_energy']:.6f} J")


def calculate_dlbi_round(packets_to_ch_list: List[int]) -> float:
    """
    Calculate Dynamic Load Balancing Index for a single round.
    
    The DLBI measures how evenly the load is distributed among cluster heads.
    A value closer to 1 indicates better load balancing.
    
    Args:
        packets_to_ch_list: List of packet counts for each cluster head
        
    Returns:
        DLBI value for the round (typically between 0 and 1)
    """
    if not packets_to_ch_list or len(packets_to_ch_list) == 0:
        return 1.0  # Perfect balance when no data
        
    packets_to_bs = len(packets_to_ch_list)
    packets_to_ch = sum(packets_to_ch_list)
    
    if packets_to_ch == 0:
        return 1.0  # Perfect balance when no packets
        
    avg_packets_to_ch = packets_to_ch / packets_to_bs
    
    # Calculate variance-based load balancing index
    variance_sum = sum((x - avg_packets_to_ch) ** 2 for x in packets_to_ch_list)
    dlbi = 1 - variance_sum / (packets_to_bs * avg_packets_to_ch ** 2)
    
    return dlbi


# Energy Model Constants (Joules)
ENERGY_CONSTANTS = {
    'E_ELEC': 50e-9,        # Energy per bit for transmission/reception
    'E_FS': 10e-12,         # Free-space model energy for short distances
    'E_MP': 0.0013e-12,     # Multi-path fading model energy for long distances  
    'E_DA': 5e-9,           # Data aggregation energy
}


def calculate_distance_threshold() -> float:
    """
    Calculate the distance threshold d0 for energy model.
    
    Returns:
        Distance threshold where transmission model changes
    """
    return np.sqrt(ENERGY_CONSTANTS['E_FS'] / ENERGY_CONSTANTS['E_MP'])


def calculate_transmission_energy(distance: float, packet_size: int) -> float:
    """
    Calculate energy required for packet transmission.
    
    Args:
        distance: Distance between transmitter and receiver
        packet_size: Size of packet in bits
        
    Returns:
        Energy required for transmission in Joules
    """
    d0 = calculate_distance_threshold()
    E_ELEC = ENERGY_CONSTANTS['E_ELEC']
    E_FS = ENERGY_CONSTANTS['E_FS']
    E_MP = ENERGY_CONSTANTS['E_MP']
    
    if distance <= d0:
        return E_ELEC * packet_size + E_FS * packet_size * distance ** 2
    else:
        return E_ELEC * packet_size + E_MP * packet_size * distance ** 4


def calculate_reception_energy(packet_size: int) -> float:
    """
    Calculate energy required for packet reception.
    
    Args:
        packet_size: Size of packet in bits
        
    Returns:
        Energy required for reception in Joules
    """
    return ENERGY_CONSTANTS['E_ELEC'] * packet_size


def calculate_aggregation_energy(packet_size: int, num_packets: int) -> float:
    """
    Calculate energy required for data aggregation.
    
    Args:
        packet_size: Size of each packet in bits
        num_packets: Number of packets to aggregate
        
    Returns:
        Energy required for aggregation in Joules
    """
    return ENERGY_CONSTANTS['E_DA'] * packet_size * num_packets