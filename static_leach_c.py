"""
Static LEACH-C Protocol Implementation

This module implements LEACH-C (LEACH-Centralized) protocol for static wireless
sensor networks. Unlike distributed LEACH, LEACH-C uses centralized cluster head
selection at the base station for optimal energy efficiency and load balancing.

The base station collects node information (position, energy) and uses optimization
algorithms to select the best cluster heads and assign followers optimally.

Key Features:
- Centralized cluster head selection using simulated annealing
- Energy-aware optimization considering remaining node energy
- Optimal cluster formation minimizing total communication distance
- Load balancing across cluster heads
- Enhanced network longevity through intelligent CH selection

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
    Static LEACH-C Node Implementation
    
    Represents a sensor node in a static centralized wireless sensor network.
    Unlike LEACH, nodes wait for centralized cluster head assignments from
    the base station rather than self-electing.
    
    Attributes:
        id: Unique node identifier
        x, y: Static position coordinates  
        env: SimPy environment for event simulation
        energy: Current energy level (Joules)
        network: Reference to parent network
        state: Current node state (ALIVE/DEAD)
        is_head: Whether node is cluster head this round (assigned by BS)
        round: Current round number
        last_ch_round: Last round this node was cluster head
        inbox: Message channels for different communication types
    """
    
    def __init__(self, id: int, x: float, y: float, env: Environment, 
                 network: 'StaticLeachCNetwork', energy: float = 0.5):
        """
        Initialize a static LEACH-C node.
        
        Args:
            id: Unique node identifier
            x: X-coordinate position
            y: Y-coordinate position  
            env: SimPy environment
            network: Parent network instance
            energy: Initial energy in Joules
        """
        self.id = id
        self.x = x
        self.y = y
        self.env = env
        self.energy = energy
        self.network = network
        self.last_ch_round = -20  # Allow immediate CH eligibility
        self.round = 0
        self.state = State.ALIVE

        # Communication channels for different message types
        self.inbox = {
            'ad_channel': simpy.Store(self.env),         # Advertisement messages
            'join_channel': simpy.Store(self.env),       # Join requests
            'data_channel': simpy.Store(self.env),       # Data messages
            'sink_channel': simpy.Store(self.env),       # Synchronization signals
            'sink_message_channel': simpy.Store(self.env) # CH assignment from BS
        }

        # Start the node's main process
        self.env.process(self.run())

    def cluster_head(self):
        """
        Execute cluster head behavior for current round.
        
        In LEACH-C, cluster heads are centrally selected, so nodes only need to:
        1. Process join requests from assigned followers
        2. Collect and aggregate data from followers  
        3. Transmit aggregated data to base station
        """
        logger.debug(f"NODE {self.id}: Centrally assigned as CH (t={self.env.now})")

        # Wait for join request phase
        yield self.env.timeout(1)
        
        # Phase 1: Process join requests from centrally assigned followers
        yield from self.collect_join_requests()

        # Wait for data transmission phase
        yield self.env.timeout(1)
        
        # Phase 2: Collect data from assigned cluster members
        packets_to_ch = yield from self.collect_data()

        # Phase 3: Generate own data if active
        if random() <= self.network.p:
            packets_to_ch += 1

        # Phase 4: Send aggregated data to base station
        if packets_to_ch > 0:
            self.network.send_agg_data(self, packets_to_ch)
            logger.debug(f"NODE {self.id}: Sent {packets_to_ch} packets to BS")

    def collect_join_requests(self):
        """
        Process join requests from centrally assigned followers.
        
        Updates the network's cluster assignment table with nodes
        that have been assigned to this cluster head by the base station.
        """
        join_channel = self.inbox['join_channel']
        join_count = len(join_channel.items)
        
        logger.debug(f"NODE {self.id}: Processing {join_count} centrally assigned join requests")
        
        # Process all pending join requests
        while len(join_channel.items) > 0:
            join_msg = yield join_channel.get()
            # Confirm follower assignment to this cluster head
            self.network.clusters[join_msg.id] = self.id

        # Assign self to own cluster
        self.network.clusters[self.id] = self.id

    def collect_data(self):
        """
        Collect data messages from centrally assigned cluster members.
        
        Returns:
            Number of data packets received from followers
        """
        data_channel = self.inbox['data_channel']
        packets_received = len(data_channel.items)
        
        logger.debug(f"NODE {self.id}: Collecting {packets_received} data packets from assigned cluster")
        
        # Process all pending data messages
        while len(data_channel.items) > 0:
            yield data_channel.get()

        return packets_received

    def follower(self, ch_id: int):
        """
        Execute follower node behavior for assigned cluster head.
        
        In LEACH-C, followers are assigned to specific cluster heads by
        the base station's optimization algorithm.
        
        Args:
            ch_id: ID of assigned cluster head
        """
        logger.debug(f"NODE {self.id}: Centrally assigned to CH {ch_id}")

        # Phase 1: Send join request to assigned cluster head
        self.network.send_join_request(self, ch_id)

        # Wait for data transmission phase
        yield self.env.timeout(1)

        # Phase 2: Send data if active this round
        if random() <= self.network.p:
            self.network.send_data(self, ch_id)
            logger.debug(f"NODE {self.id}: Sent data to assigned CH {ch_id}")

    def send(self, dest, message: Message, channel: str):
        """
        Send message to destination node with energy calculation.
        
        Args:
            dest: Destination node
            message: Message to send
            channel: Communication channel name
        """
        # Skip communication if either node is dead
        if self.is_dead() or dest.is_dead():
            return

        # Calculate communication distance and energy cost
        distance = self.compute_distance(dest.x, dest.y)
        
        # Energy model parameters
        packet_size = self.network.packet_size
        E_ELEC = ENERGY_CONSTANTS['E_ELEC']
        E_FS = ENERGY_CONSTANTS['E_FS']
        E_MP = ENERGY_CONSTANTS['E_MP']
        D0 = self.network.D0
        
        # Calculate transmission energy based on distance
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

    def get_ch_id(self):
        """
        Receive cluster head assignment from base station.
        
        Returns:
            ID of assigned cluster head
        """
        msg = yield self.inbox['sink_message_channel'].get()
        self.energy -= self.network.E_RX  # Energy cost for receiving assignment
        return msg.data['ch_id']

    def send_node_info_to_sink(self):
        """
        Send node information to base station for centralized optimization.
        
        Transmits current position, energy level, and ID to enable the base
        station to make optimal cluster head selection and assignment decisions.
        """
        if self.is_dead():
            return

        # Calculate transmission cost to base station
        distance = self.compute_distance(self.network.sink.x, self.network.sink.y)
        packet_size = self.network.packet_size
        E_ELEC = ENERGY_CONSTANTS['E_ELEC']
        E_FS = ENERGY_CONSTANTS['E_FS']
        E_MP = ENERGY_CONSTANTS['E_MP']
        D0 = self.network.D0
        
        # Energy cost for sending node info to BS
        if distance < D0:
            tx_energy = E_ELEC * packet_size + E_FS * packet_size * distance ** 2
        else:
            tx_energy = E_ELEC * packet_size + E_MP * packet_size * distance ** 4
            
        self.energy -= tx_energy
        
        # Send node information message
        info_msg = Message(
            self.id,
            MessageType.ELECTION,
            {
                'x': self.x,
                'y': self.y,
                'energy': self.energy,
                'id': self.id
            }
        )
        self.network.send_node_info_to_sink(info_msg)
        
        logger.debug(f"NODE {self.id}: Sent info to BS (Energy: {self.energy:.6f})")

    def run(self):
        """
        Main node execution loop for LEACH-C.
        
        Each iteration represents one communication round where the node:
        1. Sends information to base station
        2. Waits for centralized cluster head assignment
        3. Acts as cluster head or follower based on assignment
        """
        while True:
            # Phase 1: Send node information to base station for optimization
            self.send_node_info_to_sink()

            # Phase 2: Wait for cluster head assignment from base station
            while len(self.inbox['sink_message_channel'].items) == 0:
                yield self.env.timeout(1)
                continue

            ch_id = yield from self.get_ch_id()
            self.is_head = (ch_id == self.id)

            if self.is_head:
                logger.debug(f"NODE {self.id}: Assigned as Cluster Head by BS (Round {self.round})")
                self.last_ch_round = self.round
                # Cluster Head behavior
                yield from self.cluster_head()
            else:
                logger.debug(f"NODE {self.id}: Assigned as Follower (Round {self.round})")
                # Follower behavior with assigned CH
                yield from self.follower(ch_id)

            # Check for energy depletion
            if self.is_dead() or self.energy < 0:
                logger.info(f"NODE {self.id}: Energy depleted at round {self.round}")
                self.state = State.DEAD
                break

            # Wait for round synchronization signal from sink
            sink_channel = self.inbox['sink_channel']
            continue_simulation = yield sink_channel.get()
            
            if not continue_simulation:
                logger.debug(f"NODE {self.id}: Simulation terminated")
                break

            self.round += 1


class Sink:
    """
    Base Station (Sink) for Static LEACH-C Network
    
    Coordinates simulation rounds, performs centralized cluster head optimization,
    and collects performance metrics. The key difference from LEACH is the
    addition of centralized optimization algorithms.
    
    Attributes:
        x, y: Base station coordinates
        round: Current round number
        messages: Queue for aggregate data messages
        nodes_messages: Queue for node information messages
        network: Reference to parent network
        env: SimPy environment
    """
    
    def __init__(self, env: Environment, network: 'StaticLeachCNetwork', 
                 x: float = 0, y: float = -100):
        """
        Initialize base station for LEACH-C.
        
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
        self.nodes_messages = Store(self.env)  # For node information collection
        
        # Start base station process
        self.env.process(self.run())

    def run(self):
        """
        Main base station coordination loop for LEACH-C.
        
        Manages simulation rounds with centralized optimization:
        1. Collect node information
        2. Optimize cluster head selection
        3. Assign nodes to optimal clusters
        4. Collect performance metrics
        """
        logger.info(f"SINK: Starting LEACH-C simulation with {self.network.N} nodes")
        
        while True:
            logger.info(f"SINK: Round {self.round:04d}/{self.network.max_rounds:04d} (LEACH-C)")
            
            # Phase 1: Wait for node information collection
            yield self.env.timeout(2)

            # Phase 2: Perform centralized cluster head optimization
            ch_assignments = yield from self.compute_CHs(max_iter=50)
            logger.debug(f"SINK: Centralized CH optimization completed")
            
            # Phase 3: Send cluster head assignments to nodes
            for node_id, assigned_ch in ch_assignments.items():
                self.network.send_CH_ID(node_id, Message(
                    id=0,  # Base station ID
                    msg_type=MessageType.ELECTION_RESULT,
                    data={'ch_id': assigned_ch}
                ))

            # Phase 4: Wait for communication phases to complete
            yield self.env.timeout(4)

            # Phase 5: Collect performance metrics
            packets_to_ch_list = []

            if len(self.messages.items) == 0:
                logger.debug(f"SINK: Muted round {self.round} - no cluster heads active")
                self.network.metrics.set_fmr(self.round)
            else:
                packets_to_ch_list = yield from self.collect_messages()

            # Calculate round metrics
            packets_to_bs = len(packets_to_ch_list)
            packets_to_ch = sum(packets_to_ch_list) if packets_to_ch_list else 0
            dlbi_r = calculate_dlbi_round(packets_to_ch_list)

            # Count alive/dead nodes
            dead_count = len([node for node in self.network.alive.values() if node.is_dead()])
            alive_count = len(self.network.alive) - dead_count
            
            # Calculate remaining energy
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
                logger.info(f"SINK: Maximum rounds reached. {alive_count}/{self.network.N} nodes alive")
                self.network.end()
                break

            if alive_count == 0:
                logger.info(f"SINK: All nodes dead at round {self.round}")
                self.network.metrics.set_ldn(self.round)
                break

            # Advance to next round
            self.round += 1
            self.network.next_round()

    def collect_messages(self):
        """
        Collect aggregate data messages from cluster heads.
        
        Returns:
            List of packet counts from each cluster head
        """
        # Get first message to start collection window
        first_message = yield self.messages.get()
        packets_to_ch = [first_message.data['packets_to_ch']]
        
        # Wait for additional messages
        yield self.env.timeout(1)

        # Collect remaining messages
        while len(self.messages.items) > 0:
            message = yield self.messages.get()
            packets_to_ch.append(message.data['packets_to_ch'])

        logger.debug(f"SINK: Collected {len(packets_to_ch)} aggregate messages")
        
        # Reset cluster assignments for next round
        self.network.clusters = [-1 for _ in range(self.network.N)]
        
        return packets_to_ch

    def compute_CHs(self, max_iter: int = 200, T: float = 100, alpha: float = 0.9):
        """
        Centralized cluster head optimization using simulated annealing.
        
        This is the core advantage of LEACH-C: intelligent cluster head selection
        that minimizes total communication distance and balances energy consumption.
        
        Args:
            max_iter: Maximum optimization iterations
            T: Initial temperature for simulated annealing
            alpha: Temperature cooling factor
            
        Returns:
            Dictionary mapping node_id to assigned cluster_head_id
        """
        # Collect node information from all active nodes
        node_list = []
        energies = []
        
        while len(self.nodes_messages.items) > 0:
            msg = yield self.nodes_messages.get()
            node = msg.data
            node_list.append(node)
            energies.append(node['energy'])

        if len(node_list) == 0:
            return {}

        # Calculate optimal number of cluster heads
        dBS = np.sqrt(self.x**2 + self.y**2)
        kopt = int((np.sqrt(self.network.N / (2 * np.pi))) * 
                   (np.sqrt(self.network.E_FS / self.network.E_MP) / dBS))
        
        N = len(node_list)
        E_avg = np.mean(energies)

        # Phase 1: Filter eligible nodes (above average energy)
        eligible_indices = [i for i, node in enumerate(node_list) if node['energy'] >= E_avg]
        
        if len(eligible_indices) == 0:
            logger.warning("No nodes with sufficient energy for CH selection")
            return {}

        # Phase 2: Initialize cluster head set randomly among eligible nodes
        if kopt > len(eligible_indices):
            kopt = len(eligible_indices)

        current_CH_indices = sample(eligible_indices, kopt)

        # Phase 3: Define cost function (total communication distance)
        def cost(CH_indices):
            total_cost = 0
            for i, node in enumerate(node_list):
                # Find distance to nearest cluster head
                distances = [
                    np.linalg.norm([node['x'] - node_list[ch]['x'], node['y'] - node_list[ch]['y']]) 
                    for ch in CH_indices
                ]
                total_cost += min(distances)
            return total_cost

        current_cost = cost(current_CH_indices)
        best_CH_indices = current_CH_indices[:]
        best_cost = current_cost

        # Phase 4: Simulated annealing optimization
        for iteration in range(max_iter):
            # Generate neighbor solution by swapping one CH
            new_CH_indices = current_CH_indices[:]
            swap_out = choice(new_CH_indices)
            swap_in_candidates = [j for j in eligible_indices if j not in new_CH_indices]
            
            if not swap_in_candidates:
                break
                
            swap_in = choice(swap_in_candidates)
            new_CH_indices.remove(swap_out)
            new_CH_indices.append(swap_in)

            # Evaluate new solution
            new_cost = cost(new_CH_indices)
            delta = new_cost - current_cost

            # Accept or reject based on simulated annealing criteria
            if delta < 0 or random() < exp(-delta / T):
                current_CH_indices = new_CH_indices
                current_cost = new_cost
                
                if new_cost < best_cost:
                    best_CH_indices = new_CH_indices
                    best_cost = new_cost

            # Cool temperature
            T *= alpha

        # Phase 5: Build optimal cluster assignments
        CHs = [node_list[i] for i in best_CH_indices]
        ch_assignments = {}
        
        # Assign each node to nearest optimal cluster head
        for node in node_list:
            nearest_CH = min(CHs, key=lambda ch: np.linalg.norm([node['x'] - ch['x'], node['y'] - ch['y']]))
            ch_assignments[node['id']] = nearest_CH['id']

        logger.debug(f"SINK: Optimized {len(CHs)} cluster heads with cost {best_cost:.2f}")
        return ch_assignments


class StaticLeachCNetwork:
    """
    Static LEACH-C Network Simulation Environment
    
    Manages the complete static LEACH-C network simulation including
    node initialization, centralized optimization, communication protocols,
    energy management, and performance metric collection.
    
    Attributes:
        max_rounds: Maximum simulation rounds
        N: Number of sensor nodes
        ch_proba: Cluster head election probability (for comparison)
        p: Node activity probability  
        nodes: List of sensor nodes
        alive: Dictionary of active nodes
        clusters: Cluster assignment array
        sink: Base station instance
        metrics: Performance metrics collector
        E_FS, E_MP: Energy model parameters for optimization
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
    ):
        """
        Initialize static LEACH-C network.
        
        Args:
            max_rounds: Maximum simulation rounds
            N: Number of sensor nodes
            dim_x: Field width in meters
            dim_y: Field height in meters
            p: Node activity probability (0-1)
            packet_size: Data packet size in bits
            ch_proba: Cluster head probability (for reference)
        """
        self.max_rounds = max_rounds
        self.N = N
        self.dim_x = dim_x
        self.dim_y = dim_y
        self.p = p
        self.packet_size = packet_size
        self.ch_proba = ch_proba

        # Initialize simulation environment
        self.env = Environment()
        self.clusters = [-1 for _ in range(N)]
        self.metrics = Metrics(self.max_rounds, N)

        # Energy model parameters
        E_ELEC = ENERGY_CONSTANTS['E_ELEC']
        self.E_FS = ENERGY_CONSTANTS['E_FS']
        self.E_MP = ENERGY_CONSTANTS['E_MP']
        E_DA = ENERGY_CONSTANTS['E_DA']
        
        self.D0 = calculate_distance_threshold()
        self.E_RX = E_ELEC * packet_size
        
        # Energy calculation functions
        self.free_space = lambda d: E_ELEC * packet_size + self.E_FS * packet_size * d**2
        self.multi_path = lambda d: E_ELEC * packet_size + self.E_MP * packet_size * d**4
        self.ch_multi_path = lambda d, num_packets: (E_ELEC + E_DA) * packet_size * num_packets + self.E_MP * packet_size * d**4

        # Initialize base station
        self.sink = Sink(env=self.env, network=self)
        
        # Initialize sensor nodes with random positions
        self.nodes = [
            Node(
                id=i,
                x=uniform(0, dim_x),
                y=uniform(0, dim_y),
                env=self.env,
                network=self
            )
            for i in range(N)
        ]
        
        # Track active nodes
        self.alive = {node.id: node for node in self.nodes}

        logger.info(f"Static LEACH-C network initialized: {N} nodes in {dim_x}x{dim_y}m field")

    def run_simulation(self):
        """Execute the complete network simulation."""
        logger.info("Starting static LEACH-C simulation...")
        self.env.run()
        self.metrics.set_ldn(self.max_rounds)
        self.metrics.set_rspi()
        logger.info("Static LEACH-C simulation completed")

    def send_join_request(self, sender: Node, ch_id: int):
        """
        Send join request from follower to assigned cluster head.
        
        Args:
            sender: Node requesting to join cluster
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
        Send data from follower to cluster head.
        
        Args:
            sender: Node sending data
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
        Send aggregated data from cluster head to base station.
        
        Args:
            ch: Cluster head node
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
        
        # Calculate energy cost for long-range transmission
        distance = ch.compute_distance(self.sink.x, self.sink.y)
        ch.energy -= self.ch_multi_path(distance, packets_to_ch)
        
        # Update node state
        if ch.energy < 0:
            ch.state = State.DEAD

    def send_CH_ID(self, node_id: int, message: Message):
        """
        Send cluster head assignment to specific node.
        
        Args:
            node_id: Target node ID
            message: Assignment message
        """
        if node_id < len(self.nodes):
            self.nodes[node_id].inbox['sink_message_channel'].put(message)

    def send_node_info_to_sink(self, message: Message):
        """
        Forward node information to base station.
        
        Args:
            message: Node information message
        """
        self.sink.nodes_messages.put(message)

    def next_round(self):
        """Coordinate advancement to next simulation round."""
        dead_nodes = []
        
        # Signal active nodes to continue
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
        """Signal simulation termination to all remaining nodes."""
        for node in self.alive.values():
            node.inbox['sink_channel'].put(False)


def run_scenario(max_rounds: int, N: int, dim_x: int, dim_y: int, 
                p: float, packet_size: int, nb_rep: int = 10):
    """
    Run multiple static LEACH-C simulations and analyze results.
    
    Args:
        max_rounds: Maximum rounds per simulation
        N: Number of nodes
        dim_x: Field width
        dim_y: Field height  
        p: Activity probability
        packet_size: Packet size in bits
        nb_rep: Number of simulation repetitions
    """
    print(f"\n{'='*60}")
    print(f"Static LEACH-C Simulation Scenario")
    print(f"Parameters: l={packet_size}, p={p}, n={N}")
    print(f"Repetitions: {nb_rep}")
    print(f"{'='*60}")
    
    metrics_list = []
    
    # Run multiple simulations
    for rep in range(nb_rep):
        logger.info(f"Running LEACH-C simulation {rep+1}/{nb_rep}")
        
        network = StaticLeachCNetwork(
            max_rounds=max_rounds,
            N=N,
            dim_x=dim_x,
            dim_y=dim_y,
            p=p,
            packet_size=packet_size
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
    print(f"\nStatic LEACH-C Results Summary ({nb_rep} runs):")
    print(f"First Muted Round: {np.mean(fmr_values):.1f} ± {np.std(fmr_values):.1f}")
    print(f"First Dead Node: {np.mean(fdn_values):.1f} ± {np.std(fdn_values):.1f}")
    print(f"Last Dead Node: {np.mean(ldn_values):.1f} ± {np.std(ldn_values):.1f}")
    print(f"Average DLBI: {np.mean(dlbi_values):.4f} ± {np.std(dlbi_values):.4f}")
    print(f"Average RSPI: {np.mean(rspi_values):.4f} ± {np.std(rspi_values):.4f}")
    
    # Generate performance plots
    plot_results(metrics_list, max_rounds, "Static LEACH-C", packet_size, p, N)


def plot_results(metrics_list: List[Metrics], max_rounds: int, 
                algorithm: str, packet_size: int, p: float, N: int):
    """
    Generate performance visualization plots.
    
    Args:
        metrics_list: List of metrics from multiple runs
        max_rounds: Maximum simulation rounds
        algorithm: Algorithm name for plot title
        packet_size: Packet size parameter
        p: Activity probability parameter
        N: Number of nodes parameter
    """
    nb_rep = len(metrics_list)
    
    # Calculate average metrics across runs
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

    # Create visualization
    plt.figure(figsize=(12, 8))
    
    plt.plot(alive_avg, label='Alive Nodes', color='g', linewidth=2)
    plt.plot(dead_avg, label='Dead Nodes', color='r', linewidth=2)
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
    # Example simulation scenarios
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