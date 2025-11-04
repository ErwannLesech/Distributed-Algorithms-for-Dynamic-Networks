"""
Dynamic LEACH Protocol Implementation

This module implements the LEACH (Low-Energy Adaptive Clustering Hierarchy) protocol
for dynamic wireless sensor networks where nodes move randomly to simulate cattle
mobility in a field.

The dynamic version extends the static LEACH with node mobility, requiring
adaptive clustering and energy management as network topology changes continuously.

Key Features:
- Distributed cluster head election with mobility consideration
- Random movement simulation for cattle monitoring
- Energy-aware probability calculation considering movement costs
- Dynamic topology adaptation
- Round-based operation with role rotation

Author: Distributed Algorithms Project
Course: EPITA - Algo Reparti  
Date: November 2025
"""

from __future__ import annotations
import simpy
import matplotlib.pyplot as plt
import logging
import numpy as np
from simpy import Environment, Store
from random import random, uniform, sample, choice
from math import inf, sqrt, exp
from typing import Dict, List, Optional

from common import (
    State, MessageType, Message, Metrics, ENERGY_CONSTANTS,
    calculate_distance_threshold, calculate_dlbi_round
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Node:
    """
    Dynamic LEACH Node Implementation
    
    Represents a mobile sensor node in a dynamic wireless sensor network.
    Nodes simulate cattle movement by randomly updating positions each round
    while maintaining energy-efficient clustering protocols.
    
    Attributes:
        id: Unique node identifier
        x, y: Current position coordinates (updated each round)
        env: SimPy environment for event simulation
        energy: Current energy level (Joules)
        network: Reference to parent network
        state: Current node state (ALIVE/DEAD)
        is_head: Whether node is cluster head this round
        round: Current round number
        last_ch_round: Last round this node was cluster head
        movement: Whether mobility is enabled
        inbox: Message channels for different communication types
    """
    
    def __init__(self, id: int, x: float, y: float, env: Environment, 
                 network: 'DynamicLeachNetwork', energy: float = 0.5, movement: bool = True):
        """
        Initialize a dynamic LEACH node.
        
        Args:
            id: Unique node identifier
            x: Initial X-coordinate position
            y: Initial Y-coordinate position
            env: SimPy environment
            network: Parent network instance
            energy: Initial energy in Joules
            movement: Enable random movement (default: True)
        """
        self.id = id
        self.x = x
        self.y = y
        self.env = env
        self.energy = energy
        self.network = network
        self.last_ch_round = -20  # Allow immediate CH eligibility
        self.round = 0
        self.movement = movement
        self.state = State.ALIVE

        # Communication channels for different message types
        self.inbox = {
            'ad_channel': simpy.Store(self.env),      # Advertisement messages
            'join_channel': simpy.Store(self.env),    # Join requests
            'data_channel': simpy.Store(self.env),    # Data messages
            'sink_channel': simpy.Store(self.env),    # Synchronization signals
        }

        # Start the node's main process
        self.env.process(self.run())

    def cluster_head(self):
        """
        Execute cluster head behavior for current round in dynamic environment.
        
        Cluster head responsibilities in mobile network:
        1. Advertise availability with current position
        2. Collect advertisements from other mobile cluster heads
        3. Process join requests from mobile followers
        4. Collect and aggregate data from followers  
        5. Transmit aggregated data to base station
        """
        # Phase 1: Advertise cluster head availability with current position
        self.advertise()
        logger.debug(f"NODE {self.id}: Mobile CH Advertisement sent at ({self.x:.1f},{self.y:.1f}) (t={self.env.now})")

        # Wait for advertisement phase to complete
        yield self.env.timeout(1)
        
        # Phase 2: Collect advertisements from other mobile CHs
        yield from self.collect_ads()

        # Wait for join request phase
        yield self.env.timeout(1)
        
        # Phase 3: Process join requests and build dynamic cluster
        yield from self.collect_join_requests()

        # Wait for data transmission phase
        yield self.env.timeout(1)
        
        # Phase 4: Collect data from mobile cluster members
        packets_to_ch = yield from self.collect_data()

        # Phase 5: Generate own data if active
        if random() <= self.network.p:
            packets_to_ch += 1

        # Phase 6: Send aggregated data to base station
        if packets_to_ch > 0:
            self.network.send_agg_data(self, packets_to_ch)
            logger.debug(f"NODE {self.id}: Sent {packets_to_ch} packets to BS from ({self.x:.1f},{self.y:.1f})")

    def advertise(self):
        """
        Broadcast cluster head advertisement with current position.
        
        In dynamic networks, position information is critical for followers
        to make informed joining decisions based on current proximity.
        """
        ad_msg = Message(
            id=self.id,
            msg_type=MessageType.ADVERTISMENT,
            data={'x': self.x, 'y': self.y}
        )
        self.network.broadcast(self, ad_msg)

    def collect_join_requests(self):
        """
        Process join requests from mobile follower nodes.
        
        Updates the network's cluster assignment table with nodes
        that have requested to join this cluster head's cluster.
        """
        join_channel = self.inbox['join_channel']
        join_count = len(join_channel.items)
        
        logger.debug(f"NODE {self.id}: Processing {join_count} mobile join requests")
        
        # Process all pending join requests
        while len(join_channel.items) > 0:
            join_msg = yield join_channel.get()
            # Assign mobile follower to this cluster head
            self.network.clusters[join_msg.id] = self.id

        # Assign self to own cluster
        self.network.clusters[self.id] = self.id

    def collect_data(self):
        """
        Collect data messages from mobile cluster members.
        
        Returns:
            Number of data packets received from mobile followers
        """
        data_channel = self.inbox['data_channel']
        packets_received = len(data_channel.items)
        
        logger.debug(f"NODE {self.id}: Collecting {packets_received} data packets from mobile cluster")
        
        # Process all pending data messages
        while len(data_channel.items) > 0:
            yield data_channel.get()

        return packets_received

    def follower(self):
        """
        Execute follower node behavior for current round in mobile environment.
        
        Mobile follower responsibilities:
        1. Wait for and collect cluster head advertisements
        2. Select optimal cluster head based on current distances
        3. Send join request to selected cluster head
        4. Transmit data to cluster head if active
        """
        # Phase 1: Wait for advertisement phase
        yield self.env.timeout(1)

        # Phase 2: Collect cluster head advertisements
        ads = yield from self.collect_ads()

        # Phase 3: Select best cluster head based on current position
        ch_id = self.find_ch(ads)
        
        if ch_id == -1:
            logger.debug(f"NODE {self.id}: No cluster heads available at ({self.x:.1f},{self.y:.1f})")
            return

        # Phase 4: Send join request to selected CH
        self.network.send_join_request(self, ch_id)
        logger.debug(f"NODE {self.id}: Mobile node joined cluster head {ch_id}")

        # Wait for data transmission phase
        yield self.env.timeout(1)

        # Phase 5: Send data if active this round
        if random() <= self.network.p:
            self.network.send_data(self, ch_id)
            logger.debug(f"NODE {self.id}: Sent data from mobile position ({self.x:.1f},{self.y:.1f})")

    def find_ch(self, ads):
        """
        Select optimal cluster head based on current proximity.
        
        In dynamic networks, distance calculations use current positions
        of both follower and potential cluster heads.
        
        Args:
            ads: List of advertisement messages from cluster heads
            
        Returns:
            ID of selected cluster head, or -1 if none available
        """
        min_dist = inf
        ch_id = -1

        # Find closest cluster head based on current positions
        for ad in ads:
            distance = self.compute_distance(ad.data['x'], ad.data['y'])
            if distance < min_dist:
                min_dist = distance
                ch_id = ad.id

        return ch_id

    def collect_ads(self):
        """
        Collect advertisement messages from mobile cluster heads.
        
        Returns:
            List of advertisement messages with position information
        """
        ad_channel = self.inbox['ad_channel']
        ads = []
        
        # Collect all pending advertisements
        while len(ad_channel.items) > 0:
            ad = yield ad_channel.get()
            ads.append(ad)

        logger.debug(f"NODE {self.id}: Collected {len(ads)} mobile advertisements")
        return ads

    def Tn(self) -> float:
        """
        Calculate cluster head election probability for mobile nodes.
        
        LEACH probability function for dynamic networks considers:
        - Desired cluster head percentage (p)
        - Time since last cluster head role
        - Current round in election cycle
        - Energy efficiency in mobile environment
        
        Returns:
            Probability of becoming cluster head this round
        """
        # Enforce minimum gap between CH roles
        if self.round - self.last_ch_round < 20:
            return 0.0

        p = self.network.ch_proba
        r = self.network.sink.round
        cycle_length = 1 // p  # Rounds per election cycle

        # LEACH probability formula adapted for mobility
        return p / (1 - p * (r % cycle_length))

    def send(self, dest, message: Message, channel: str):
        """
        Send message to destination node with dynamic energy calculation.
        
        Energy costs in dynamic networks account for potentially changing
        distances between nodes due to mobility.
        
        Args:
            dest: Destination node
            message: Message to send
            channel: Communication channel name
        """
        # Skip communication if either node is dead
        if self.is_dead() or dest.is_dead():
            return

        # Calculate current communication distance
        distance = self.compute_distance(dest.x, dest.y)
        
        # Energy model parameters
        packet_size = self.network.packet_size
        E_ELEC = ENERGY_CONSTANTS['E_ELEC']
        E_FS = ENERGY_CONSTANTS['E_FS']
        E_MP = ENERGY_CONSTANTS['E_MP']
        D0 = self.network.D0
        
        # Calculate transmission energy based on current distance
        if distance < D0:
            tx_energy = E_ELEC * packet_size + E_FS * packet_size * distance ** 2
        else:
            tx_energy = E_ELEC * packet_size + E_MP * packet_size * distance ** 4
            
        # Calculate reception energy
        rx_energy = E_ELEC * packet_size

        # Deduct energy costs
        self.energy -= tx_energy
        dest.energy -= rx_energy

        # Deliver message
        dest.inbox[channel].put(message)

        # Update node states based on energy
        if self.energy < 0:
            self.state = State.DEAD
        if dest.energy < 0:
            dest.state = State.DEAD

    def move(self):
        """
        Simulate random cattle movement within field boundaries.
        
        Implements bounded random walk to simulate realistic cattle
        movement patterns while keeping nodes within the monitoring area.
        """
        if not self.movement:
            return
            
        # Generate random movement delta
        dx = uniform(-self.network.m, self.network.m)
        dy = uniform(-self.network.m, self.network.m)

        # Update position with boundary constraints
        self.x = min(max(0, self.x + dx), self.network.dim_x)
        self.y = min(max(0, self.y + dy), self.network.dim_y)
        
        logger.debug(f"NODE {self.id}: Moved to ({self.x:.1f},{self.y:.1f})")

    def compute_distance(self, x: float, y: float) -> float:
        """
        Calculate Euclidean distance to given coordinates.
        
        Args:
            x: Target x-coordinate
            y: Target y-coordinate
            
        Returns:
            Euclidean distance
        """
        dx = self.x - x
        dy = self.y - y
        return sqrt(dx**2 + dy**2)

    def is_dead(self) -> bool:
        """Check if node has depleted energy."""
        return self.state == State.DEAD

    def run(self):
        """
        Main node execution loop for dynamic environment.
        
        Each iteration represents one communication round where the mobile node
        either acts as cluster head or follower, followed by movement simulation.
        """
        while True:
            # Determine role for this round
            self.is_head = random() < self.Tn()

            if self.is_head:
                logger.debug(f"NODE {self.id}: Acting as Mobile Cluster Head (Round {self.round})")
                self.last_ch_round = self.round
                yield from self.cluster_head()
            else:
                logger.debug(f"NODE {self.id}: Acting as Mobile Follower (Round {self.round})")
                yield from self.follower()

            # Check for energy depletion
            if self.is_dead() or self.energy < 0:
                logger.info(f"NODE {self.id}: Energy depleted at round {self.round} at ({self.x:.1f},{self.y:.1f})")
                self.state = State.DEAD
                break

            # Simulate cattle movement
            if self.movement:
                self.move()

            # Wait for round synchronization signal from sink
            sink_channel = self.inbox['sink_channel']
            continue_simulation = yield sink_channel.get()
            
            if not continue_simulation:
                logger.debug(f"NODE {self.id}: Simulation terminated")
                break

            self.round += 1


class Sink:
    """
    Base Station (Sink) for Dynamic LEACH Network
    
    Coordinates simulation rounds and collects performance metrics for
    mobile sensor networks. Handles the additional complexity of tracking
    mobile nodes and their changing positions.
    
    Attributes:
        x, y: Base station coordinates (fixed)
        round: Current round number
        messages: Queue for aggregate data messages
        network: Reference to parent network
        env: SimPy environment
    """
    
    def __init__(self, env: Environment, network: 'DynamicLeachNetwork', 
                 x: float = 0, y: float = -100):
        """
        Initialize base station for dynamic network.
        
        Args:
            env: SimPy environment
            network: Parent network instance
            x: X-coordinate (default: 0)
            y: Y-coordinate (default: -100, outside sensor field)
        """
        self.x = x
        self.y = y
        self.network = network
        self.round = 1
        self.env = env
        self.messages = Store(self.env)
        
        # Start base station process
        self.env.process(self.run())

    def run(self):
        """
        Main base station coordination loop for dynamic network.
        
        Manages simulation rounds, collects performance metrics from mobile nodes,
        and coordinates node synchronization in changing topology.
        """
        logger.info(f"SINK: Starting dynamic simulation with {self.network.N} mobile nodes")
        
        while True:
            logger.info(f"SINK: Round {self.round:04d}/{self.network.max_rounds:04d} (Dynamic)")
            
            # Wait for mobile communication phases to complete
            yield self.env.timeout(5)

            # Collect performance metrics for this round
            packets_to_ch_list = []

            if len(self.messages.items) == 0:
                logger.debug(f"SINK: Muted round {self.round} - no mobile cluster heads active")
                self.network.metrics.set_fmr(self.round)
            else:
                packets_to_ch_list = yield from self.collect_messages()

            # Calculate round metrics
            packets_to_bs = len(packets_to_ch_list)
            packets_to_ch = sum(packets_to_ch_list) if packets_to_ch_list else 0
            dlbi_r = calculate_dlbi_round(packets_to_ch_list)

            # Count alive/dead mobile nodes
            dead_count = len([node for node in self.network.alive.values() if node.is_dead()])
            alive_count = len(self.network.alive) - dead_count
            
            # Calculate remaining energy in mobile network
            remaining_energy = sum([
                node.energy for node in self.network.alive.values() 
                if not node.is_dead()
            ])

            # Update first dead node metric
            if dead_count > 0:
                self.network.metrics.set_fdn(self.round)

            # Record round metrics
            self.network.metrics.collect(
                self.round,
                dead_count=self.network.N - alive_count,
                alive_count=alive_count,
                packets_to_ch=packets_to_ch,
                packets_to_bs=packets_to_bs,
                remaining_energy=remaining_energy,
                dlbi_r=dlbi_r,
            )

            # Check termination conditions
            if self.round == self.network.max_rounds:
                logger.info(f"SINK: Maximum rounds reached. {alive_count}/{self.network.N} mobile nodes alive")
                self.network.end()
                break

            if alive_count == 0:
                logger.info(f"SINK: All mobile nodes dead at round {self.round}")
                self.network.metrics.set_ldn(self.round)
                break

            # Advance to next round
            self.round += 1
            self.network.next_round()

    def collect_messages(self):
        """
        Collect aggregate data messages from mobile cluster heads.
        
        Returns:
            List of packet counts from each mobile cluster head
        """
        # Get first message to start collection window
        first_message = yield self.messages.get()
        packets_to_ch = [first_message.data['packets_to_ch']]
        
        # Wait for additional messages from mobile CHs
        yield self.env.timeout(1)

        # Collect remaining messages
        while len(self.messages.items) > 0:
            message = yield self.messages.get()
            packets_to_ch.append(message.data['packets_to_ch'])

        logger.debug(f"SINK: Collected {len(packets_to_ch)} aggregate messages from mobile CHs")
        
        # Reset cluster assignments for next round
        self.network.clusters = [-1 for _ in range(self.network.N)]
        
        return packets_to_ch


class DynamicLeachNetwork:
    """
    Dynamic LEACH Network Simulation Environment
    
    Manages the complete dynamic LEACH network simulation including
    mobile node initialization, communication protocols, movement simulation,
    energy management, and performance metric collection.
    
    Attributes:
        max_rounds: Maximum simulation rounds
        N: Number of mobile sensor nodes
        ch_proba: Cluster head election probability
        p: Node activity probability  
        nodes: List of mobile sensor nodes
        alive: Dictionary of active mobile nodes
        clusters: Cluster assignment array
        sink: Base station instance
        metrics: Performance metrics collector
        m: Maximum movement distance per round
    """
    
    def __init__(
        self,
        max_rounds: int,
        N: int,
        dim_x: int,
        dim_y: int,
        p: float,
        packet_size: int,
        ch_proba: float = 0.05,
        m: float = 0.5,
        movement: bool = True,
    ):
        """
        Initialize dynamic LEACH network.
        
        Args:
            max_rounds: Maximum simulation rounds
            N: Number of mobile sensor nodes
            dim_x: Field width in meters
            dim_y: Field height in meters
            p: Node activity probability (0-1)
            packet_size: Data packet size in bits
            ch_proba: Cluster head probability (default: 0.05)
            m: Maximum movement distance per round (default: 0.5m)
            movement: Enable node mobility (default: True)
        """
        self.max_rounds = max_rounds
        self.N = N
        self.dim_x = dim_x
        self.dim_y = dim_y
        self.p = p
        self.packet_size = packet_size
        self.ch_proba = ch_proba
        self.m = m  # Maximum movement distance per round

        # Initialize simulation environment
        self.env = Environment()
        self.clusters = [-1 for _ in range(N)]
        self.metrics = Metrics(self.max_rounds, N)

        # Energy model parameters
        E_ELEC = ENERGY_CONSTANTS['E_ELEC']
        E_FS = ENERGY_CONSTANTS['E_FS']
        E_MP = ENERGY_CONSTANTS['E_MP']
        E_DA = ENERGY_CONSTANTS['E_DA']
        
        self.D0 = calculate_distance_threshold()
        self.E_RX = E_ELEC * packet_size
        
        # Energy calculation functions for mobile nodes
        self.free_space = lambda d: E_ELEC * packet_size + E_FS * packet_size * d**2
        self.multi_path = lambda d: E_ELEC * packet_size + E_MP * packet_size * d**4
        self.ch_multi_path = lambda d, num_packets: (E_ELEC + E_DA) * packet_size * num_packets + E_MP * packet_size * d**4

        # Initialize base station
        self.sink = Sink(env=self.env, network=self)
        
        # Initialize mobile sensor nodes with random positions
        self.nodes = [
            Node(
                id=i,
                x=uniform(0, dim_x),
                y=uniform(0, dim_y),
                env=self.env,
                network=self,
                movement=movement
            )
            for i in range(N)
        ]
        
        # Track active mobile nodes
        self.alive = {node.id: node for node in self.nodes}

        logger.info(f"Dynamic LEACH network initialized: {N} mobile nodes in {dim_x}x{dim_y}m field")
        logger.info(f"Movement enabled: {movement}, Max movement: {m}m/round")

    def run_simulation(self):
        """Execute the complete dynamic network simulation."""
        logger.info("Starting dynamic LEACH simulation with mobile nodes...")
        self.env.run()
        self.metrics.set_ldn(self.max_rounds)
        self.metrics.set_rspi()
        logger.info("Dynamic LEACH simulation completed")

    def broadcast(self, sender: Node, message: Message):
        """
        Broadcast message from mobile cluster head to all mobile nodes.
        
        Args:
            sender: Mobile cluster head broadcasting the message
            message: Advertisement message with position information
        """
        for node_id, node in self.alive.items():
            if node_id != sender.id:
                sender.send(node, message, 'ad_channel')

    def send_join_request(self, sender: Node, ch_id: int):
        """
        Send join request from mobile follower to mobile cluster head.
        
        Args:
            sender: Mobile node requesting to join cluster
            ch_id: Target cluster head ID
        """
        if ch_id < len(self.nodes):
            join_msg = Message(
                id=sender.id,
                msg_type=MessageType.JOIN_MESSAGE,
                data={}
            )
            sender.send(self.nodes[ch_id], join_msg, 'join_channel')

    def send_data(self, sender: Node, ch_id: int):
        """
        Send data from mobile follower to mobile cluster head.
        
        Args:
            sender: Mobile node sending data
            ch_id: Target cluster head ID
        """
        if ch_id < len(self.nodes):
            data_msg = Message(
                id=sender.id,
                msg_type=MessageType.DATA,
                data={}
            )
            sender.send(self.nodes[ch_id], data_msg, 'data_channel')

    def send_agg_data(self, ch: Node, packets_to_ch: int):
        """
        Send aggregated data from mobile cluster head to base station.
        
        Args:
            ch: Mobile cluster head node
            packets_to_ch: Number of packets aggregated
        """
        if ch.is_dead():
            return

        # Create aggregate message
        agg_msg = Message(
            ch.id,
            msg_type=MessageType.AGGREGATE,
            data={'packets_to_ch': packets_to_ch}
        )
        
        # Send to base station
        self.sink.messages.put(agg_msg)
        
        # Calculate energy cost for long-range transmission from mobile position
        distance = ch.compute_distance(self.sink.x, self.sink.y)
        ch.energy -= self.ch_multi_path(distance, packets_to_ch)
        
        # Update node state
        if ch.energy < 0:
            ch.state = State.DEAD

    def next_round(self):
        """Coordinate advancement to next simulation round for mobile nodes."""
        dead_nodes = []
        
        # Signal active mobile nodes to continue
        for node_id, node in self.alive.items():
            if node.is_dead():
                dead_nodes.append(node_id)
                node.inbox['sink_channel'].put(False)
            else:
                node.inbox['sink_channel'].put(True)

        # Remove dead nodes from active list
        for node_id in dead_nodes:
            del self.alive[node_id]

    def end(self):
        """Signal simulation termination to all remaining mobile nodes."""
        for node in self.alive.values():
            node.inbox['sink_channel'].put(False)


def run_scenario(max_rounds: int, N: int, dim_x: int, dim_y: int, 
                p: float, packet_size: int, nb_rep: int = 10):
    """
    Run multiple dynamic LEACH simulations and analyze results.
    
    Args:
        max_rounds: Maximum rounds per simulation
        N: Number of mobile nodes
        dim_x: Field width
        dim_y: Field height  
        p: Activity probability
        packet_size: Packet size in bits
        nb_rep: Number of simulation repetitions
    """
    print(f"\n{'='*60}")
    print(f"Dynamic LEACH Simulation Scenario")
    print(f"Parameters: l={packet_size}, p={p}, n={N}")
    print(f"Repetitions: {nb_rep}")
    print(f"{'='*60}")
    
    metrics_list = []
    
    # Run multiple dynamic simulations
    for rep in range(nb_rep):
        logger.info(f"Running dynamic simulation {rep+1}/{nb_rep}")
        
        network = DynamicLeachNetwork(
            max_rounds=max_rounds,
            N=N,
            dim_x=dim_x,
            dim_y=dim_y,
            p=p,
            packet_size=packet_size,
            movement=True  # Enable mobility
        )
        
        network.run_simulation()
        metrics_list.append(network.metrics)

    # Calculate aggregate statistics
    fmr_values = [m.fmr for m in metrics_list if m.fmr != -1]
    fdn_values = [m.fdn for m in metrics_list if m.fdn != -1]
    ldn_values = [m.ldn for m in metrics_list if m.ldn != -1]
    dlbi_values = [np.mean(m.dlbi) for m in metrics_list if m.dlbi]
    rspi_values = [m.rspi for m in metrics_list]
    
    # Print results
    print(f"\nDynamic LEACH Results Summary ({nb_rep} runs):")
    print(f"First Muted Round: {np.mean(fmr_values):.1f} ± {np.std(fmr_values):.1f}")
    print(f"First Dead Node: {np.mean(fdn_values):.1f} ± {np.std(fdn_values):.1f}")
    print(f"Last Dead Node: {np.mean(ldn_values):.1f} ± {np.std(ldn_values):.1f}")
    print(f"Average DLBI: {np.mean(dlbi_values):.4f} ± {np.std(dlbi_values):.4f}")
    print(f"Average RSPI: {np.mean(rspi_values):.4f} ± {np.std(rspi_values):.4f}")
    
    # Generate performance plots
    plot_results(metrics_list, max_rounds, "Dynamic LEACH", packet_size, p, N)


def plot_results(metrics_list: List[Metrics], max_rounds: int, 
                algorithm: str, packet_size: int, p: float, N: int):
    """
    Generate performance visualization plots for dynamic network.
    
    Args:
        metrics_list: List of metrics from multiple runs
        max_rounds: Maximum simulation rounds
        algorithm: Algorithm name for plot title
        packet_size: Packet size parameter
        p: Activity probability parameter
        N: Number of nodes parameter
    """
    nb_rep = len(metrics_list)
    
    # Calculate average metrics across dynamic runs
    alive_avg = [np.mean([metrics_list[j].alive_counts[i] for j in range(nb_rep)]) 
                 for i in range(max_rounds)]
    dead_avg = [np.mean([metrics_list[j].dead_counts[i] for j in range(nb_rep)]) 
                for i in range(max_rounds)]
    packets_bs_avg = [np.mean([metrics_list[j].packets_to_bs[i] for j in range(nb_rep)]) 
                      for i in range(max_rounds)]
    packets_ch_avg = [np.mean([metrics_list[j].packets_to_ch[i] for j in range(nb_rep)]) 
                      for i in range(max_rounds)]
    energy_avg = [np.mean([metrics_list[j].remaining_energy[i] for j in range(nb_rep)]) 
                  for i in range(max_rounds)]

    # Create visualization for dynamic network performance
    plt.figure(figsize=(12, 8))
    
    plt.plot(alive_avg, label='Alive Mobile Nodes', color='g', linewidth=2)
    plt.plot(dead_avg, label='Dead Mobile Nodes', color='r', linewidth=2)
    plt.plot(packets_bs_avg, label='Packets to BS', color='b', linewidth=2)
    plt.plot(packets_ch_avg, label='Packets to CH', color='orange', linewidth=2)
    plt.plot(energy_avg, label='Remaining Energy', color='purple', linewidth=2)
    
    plt.xlabel('Rounds', fontsize=14, fontweight='bold')
    plt.ylabel('Count', fontsize=14, fontweight='bold')
    plt.title(f'{algorithm} Performance (l={packet_size}, p={p}, n={N})', 
              fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example dynamic simulation scenarios
    scenarios = [
        (2000, 0.05, 100),
        (2000, 0.5, 100),
        (2000, 0.95, 100),
        (4000, 0.05, 100),
        (4000, 0.05, 200),
        (4000, 0.1, 200),
    ]
    
    for packet_size, p, N in scenarios:
        run_scenario(
            max_rounds=1000,
            N=N,
            dim_x=100,
            dim_y=100,
            p=p,
            packet_size=packet_size,
            nb_rep=10
        )