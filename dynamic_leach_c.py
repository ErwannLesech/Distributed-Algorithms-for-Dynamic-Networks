"""
Dynamic LEACH-C Protocol Implementation

This module implements LEACH-C (LEACH-Centralized) protocol for dynamic wireless
sensor networks where nodes move randomly to simulate cattle mobility. This combines
the centralized optimization advantages of LEACH-C with adaptive clustering for
mobile environments.

The dynamic version extends static LEACH-C with node mobility considerations,
requiring the base station to continuously track node positions and optimize
cluster formation based on changing network topology.

Key Features:
- Centralized cluster head selection with mobility awareness
- Position-aware optimization algorithms
- Energy-efficient clustering for mobile nodes
- Adaptive topology management
- Real-time cluster reconfiguration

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
    Dynamic LEACH-C Node Implementation
    
    Represents a mobile sensor node in a dynamic centralized wireless sensor network.
    Nodes move randomly to simulate cattle and wait for centralized cluster head
    assignments from the base station based on their current positions and energy levels.
    
    Attributes:
        id: Unique node identifier
        x, y: Current position coordinates (updated each round)
        env: SimPy environment for event simulation
        energy: Current energy level (Joules)
        network: Reference to parent network
        state: Current node state (ALIVE/DEAD)
        is_head: Whether node is cluster head this round (assigned by mobile-aware BS)
        round: Current round number
        last_ch_round: Last round this node was cluster head
        movement: Whether mobility is enabled
        inbox: Message channels for different communication types
    """
    
    def __init__(self, id: int, x: float, y: float, env: Environment, 
                 network: 'DynamicLeachCNetwork', energy: float = 0.5, movement: bool = True):
        """
        Initialize a dynamic LEACH-C node.
        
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
            'ad_channel': simpy.Store(self.env),         # Advertisement messages
            'join_channel': simpy.Store(self.env),       # Join requests
            'data_channel': simpy.Store(self.env),       # Data messages
            'sink_channel': simpy.Store(self.env),       # Synchronization signals
            'sink_message_channel': simpy.Store(self.env) # CH assignment from mobile-aware BS
        }

        # Start the node's main process
        self.env.process(self.run())

    def cluster_head(self):
        """
        Execute cluster head behavior for current round in mobile environment.
        
        In dynamic LEACH-C, cluster heads are optimally selected by the base station
        considering current node positions and energy levels. Mobile CHs need to:
        1. Process join requests from mobile followers assigned by BS
        2. Collect and aggregate data from mobile followers  
        3. Transmit aggregated data to base station from current position
        """
        logger.debug(f"NODE {self.id}: Mobile node centrally assigned as CH at ({self.x:.1f},{self.y:.1f}) (t={self.env.now})")

        # Wait for join request phase
        yield self.env.timeout(1)
        
        # Phase 1: Process join requests from mobile followers assigned by BS
        yield from self.collect_join_requests()

        # Wait for data transmission phase
        yield self.env.timeout(1)
        
        # Phase 2: Collect data from mobile cluster members
        packets_to_ch = yield from self.collect_data()

        # Phase 3: Generate own data if active
        if random() <= self.network.p:
            packets_to_ch += 1

        # Phase 4: Send aggregated data to base station from current mobile position
        if packets_to_ch > 0:
            self.network.send_agg_data(self, packets_to_ch)
            logger.debug(f"NODE {self.id}: Sent {packets_to_ch} packets to BS from mobile position ({self.x:.1f},{self.y:.1f})")

    def collect_join_requests(self):
        """
        Process join requests from mobile followers assigned by centralized optimization.
        
        Updates the network's cluster assignment table with mobile nodes
        that have been optimally assigned to this cluster head by the base station.
        """
        join_channel = self.inbox['join_channel']
        join_count = len(join_channel.items)
        
        logger.debug(f"NODE {self.id}: Processing {join_count} mobile join requests from centralized assignment")
        
        # Process all pending join requests
        while len(join_channel.items) > 0:
            join_msg = yield join_channel.get()
            # Confirm mobile follower assignment to this cluster head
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
        
        logger.debug(f"NODE {self.id}: Collecting {packets_received} data packets from mobile cluster members")
        
        # Process all pending data messages
        while len(data_channel.items) > 0:
            yield data_channel.get()

        return packets_received

    def follower(self, ch_id: int):
        """
        Execute follower node behavior for assigned mobile cluster head.
        
        In dynamic LEACH-C, mobile followers are optimally assigned to mobile cluster heads
        by the base station's position-aware optimization algorithm.
        
        Args:
            ch_id: ID of mobile cluster head assigned by BS
        """
        logger.debug(f"NODE {self.id}: Mobile node centrally assigned to mobile CH {ch_id} at ({self.x:.1f},{self.y:.1f})")

        # Phase 1: Send join request to assigned mobile cluster head
        self.network.send_join_request(self, ch_id)

        # Wait for data transmission phase
        yield self.env.timeout(1)

        # Phase 2: Send data if active this round
        if random() <= self.network.p:
            self.network.send_data(self, ch_id)
            logger.debug(f"NODE {self.id}: Sent data from mobile position ({self.x:.1f},{self.y:.1f}) to mobile CH {ch_id}")

    def send(self, dest, message: Message, channel: str):
        """
        Send message to destination node with dynamic energy calculation.
        
        Energy costs in dynamic LEACH-C account for potentially changing
        distances between mobile nodes.
        
        Args:
            dest: Destination node
            message: Message to send
            channel: Communication channel name
        """
        # Skip communication if either node is dead
        if self.is_dead() or dest.is_dead():
            return

        # Calculate current communication distance between mobile nodes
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
        
        Implements bounded random walk to simulate realistic mobile cattle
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
        
        logger.debug(f"NODE {self.id}: Mobile node moved to ({self.x:.1f},{self.y:.1f})")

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
        Receive mobile cluster head assignment from base station.
        
        Returns:
            ID of assigned mobile cluster head
        """
        msg = yield self.inbox['sink_message_channel'].get()
        self.energy -= self.network.E_RX  # Energy cost for receiving assignment
        return msg.data['ch_id']

    def send_node_info_to_sink(self):
        """
        Send current mobile node information to base station for position-aware optimization.
        
        Transmits current position, energy level, and ID to enable the base
        station to make optimal cluster head selection considering mobility.
        """
        if self.is_dead():
            return

        # Calculate transmission cost to base station from current mobile position
        distance = self.compute_distance(self.network.sink.x, self.network.sink.y)
        packet_size = self.network.packet_size
        E_ELEC = ENERGY_CONSTANTS['E_ELEC']
        E_FS = ENERGY_CONSTANTS['E_FS']
        E_MP = ENERGY_CONSTANTS['E_MP']
        D0 = self.network.D0
        
        # Energy cost for sending mobile node info to BS
        if distance < D0:
            tx_energy = E_ELEC * packet_size + E_FS * packet_size * distance ** 2
        else:
            tx_energy = E_ELEC * packet_size + E_MP * packet_size * distance ** 4
            
        self.energy -= tx_energy
        
        # Send current mobile node information message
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
        
        logger.debug(f"NODE {self.id}: Sent mobile info to BS from ({self.x:.1f},{self.y:.1f}) (Energy: {self.energy:.6f})")

    def run(self):
        """
        Main node execution loop for dynamic LEACH-C.
        
        Each iteration represents one communication round where the mobile node:
        1. Sends current position information to base station
        2. Waits for position-aware centralized cluster head assignment
        3. Acts as cluster head or follower based on mobile-aware assignment
        4. Simulates cattle movement
        """
        while True:
            # Phase 1: Send current mobile node information to base station for position-aware optimization
            self.send_node_info_to_sink()

            # Phase 2: Wait for mobile-aware cluster head assignment from base station
            while len(self.inbox['sink_message_channel'].items) == 0:
                yield self.env.timeout(1)
                continue

            ch_id = yield from self.get_ch_id()
            self.is_head = (ch_id == self.id)

            if self.is_head:
                logger.debug(f"NODE {self.id}: Mobile node assigned as CH by position-aware BS (Round {self.round})")
                self.last_ch_round = self.round
                # Mobile cluster Head behavior
                yield from self.cluster_head()
            else:
                logger.debug(f"NODE {self.id}: Mobile node assigned as Follower (Round {self.round})")
                # Mobile follower behavior with assigned mobile CH
                yield from self.follower(ch_id)

            # Check for energy depletion
            if self.is_dead() or self.energy < 0:
                logger.info(f"NODE {self.id}: Mobile node energy depleted at round {self.round} at ({self.x:.1f},{self.y:.1f})")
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
    Base Station (Sink) for Dynamic LEACH-C Network
    
    Coordinates simulation rounds, performs position-aware centralized cluster head optimization,
    and collects performance metrics for mobile networks. Handles the additional complexity
    of tracking mobile nodes and optimizing clusters based on changing positions.
    
    Attributes:
        x, y: Base station coordinates (fixed)
        round: Current round number
        messages: Queue for aggregate data messages
        nodes_messages: Queue for mobile node information messages
        network: Reference to parent network
        env: SimPy environment
    """
    
    def __init__(self, env: Environment, network: 'DynamicLeachCNetwork', 
                 x: float = 0, y: float = -100):
        """
        Initialize base station for dynamic LEACH-C.
        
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
        self.nodes_messages = Store(self.env)  # For mobile node information collection
        
        # Start base station process
        self.env.process(self.run())

    def run(self):
        """
        Main base station coordination loop for dynamic LEACH-C.
        
        Manages simulation rounds with position-aware centralized optimization:
        1. Collect current mobile node information
        2. Optimize cluster head selection considering positions and mobility
        3. Assign mobile nodes to optimal clusters
        4. Collect performance metrics from mobile network
        """
        logger.info(f"SINK: Starting dynamic LEACH-C simulation with {self.network.N} mobile nodes")
        
        while True:
            logger.info(f"SINK: Round {self.round:04d}/{self.network.max_rounds:04d} (Dynamic LEACH-C)")
            
            # Phase 1: Wait for mobile node information collection
            yield self.env.timeout(2)

            # Phase 2: Perform position-aware centralized cluster head optimization
            ch_assignments = yield from self.compute_CHs(max_iter=50)
            logger.debug(f"SINK: Position-aware centralized CH optimization completed")
            
            # Phase 3: Send cluster head assignments to mobile nodes
            for node_id, assigned_ch in ch_assignments.items():
                self.network.send_CH_ID(node_id, Message(
                    id=0,  # Base station ID
                    msg_type=MessageType.ELECTION_RESULT,
                    data={'ch_id': assigned_ch}
                ))

            # Phase 4: Wait for mobile communication phases to complete
            yield self.env.timeout(4)

            # Phase 5: Collect performance metrics from mobile network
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

    def compute_CHs(self, max_iter: int = 200, T: float = 100, alpha: float = 0.9):
        """
        Position-aware centralized cluster head optimization using simulated annealing.
        
        This is the core advantage of dynamic LEACH-C: intelligent cluster head selection
        that considers current mobile node positions and minimizes total communication distance
        in a dynamic environment.
        
        Args:
            max_iter: Maximum optimization iterations
            T: Initial temperature for simulated annealing
            alpha: Temperature cooling factor
            
        Returns:
            Dictionary mapping mobile node_id to assigned mobile cluster_head_id
        """
        # Collect current mobile node information from all active nodes
        node_list = []
        energies = []
        
        while len(self.nodes_messages.items) > 0:
            msg = yield self.nodes_messages.get()
            node = msg.data
            node_list.append(node)
            energies.append(node['energy'])

        if len(node_list) == 0:
            return {}

        # Calculate optimal number of cluster heads for mobile network
        dBS = np.sqrt(self.x**2 + self.y**2)
        kopt = int((np.sqrt(self.network.N / (2 * np.pi))) * 
                   (np.sqrt(self.network.E_FS / self.network.E_MP) / dBS))
        
        N = len(node_list)
        E_avg = np.mean(energies)

        # Phase 1: Filter eligible mobile nodes (above average energy)
        eligible_indices = [i for i, node in enumerate(node_list) if node['energy'] >= E_avg]
        
        if len(eligible_indices) == 0:
            logger.warning("No mobile nodes with sufficient energy for CH selection")
            return {}

        # Phase 2: Initialize cluster head set randomly among eligible mobile nodes
        if kopt > len(eligible_indices):
            kopt = len(eligible_indices)

        current_CH_indices = sample(eligible_indices, kopt)

        # Phase 3: Define cost function for mobile network (total communication distance based on current positions)
        def cost(CH_indices):
            total_cost = 0
            for i, node in enumerate(node_list):
                # Find distance to nearest cluster head based on current positions
                distances = [
                    np.linalg.norm([node['x'] - node_list[ch]['x'], node['y'] - node_list[ch]['y']]) 
                    for ch in CH_indices
                ]
                total_cost += min(distances)
            return total_cost

        current_cost = cost(current_CH_indices)
        best_CH_indices = current_CH_indices[:]
        best_cost = current_cost

        # Phase 4: Simulated annealing optimization for mobile network
        for iteration in range(max_iter):
            # Generate neighbor solution by swapping one mobile CH
            new_CH_indices = current_CH_indices[:]
            swap_out = choice(new_CH_indices)
            swap_in_candidates = [j for j in eligible_indices if j not in new_CH_indices]
            
            if not swap_in_candidates:
                break
                
            swap_in = choice(swap_in_candidates)
            new_CH_indices.remove(swap_out)
            new_CH_indices.append(swap_in)

            # Evaluate new solution based on current mobile positions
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

        # Phase 5: Build optimal cluster assignments for current mobile positions
        CHs = [node_list[i] for i in best_CH_indices]
        ch_assignments = {}
        
        # Assign each mobile node to nearest optimal cluster head based on current positions
        for node in node_list:
            nearest_CH = min(CHs, key=lambda ch: np.linalg.norm([node['x'] - ch['x'], node['y'] - ch['y']]))
            ch_assignments[node['id']] = nearest_CH['id']

        logger.debug(f"SINK: Optimized {len(CHs)} mobile cluster heads with cost {best_cost:.2f}")
        return ch_assignments


class DynamicLeachCNetwork:
    """
    Dynamic LEACH-C Network Simulation Environment
    
    Manages the complete dynamic LEACH-C network simulation including
    mobile node initialization, position-aware centralized optimization, 
    communication protocols, movement simulation, energy management, 
    and performance metric collection.
    
    Attributes:
        max_rounds: Maximum simulation rounds
        N: Number of mobile sensor nodes
        ch_proba: Cluster head election probability (for comparison)
        p: Node activity probability  
        nodes: List of mobile sensor nodes
        alive: Dictionary of active mobile nodes
        clusters: Cluster assignment array
        sink: Base station instance
        metrics: Performance metrics collector
        m: Maximum movement distance per round
        E_FS, E_MP: Energy model parameters for position-aware optimization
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
        Initialize dynamic LEACH-C network.
        
        Args:
            max_rounds: Maximum simulation rounds
            N: Number of mobile sensor nodes
            dim_x: Field width in meters
            dim_y: Field height in meters
            p: Node activity probability (0-1)
            packet_size: Data packet size in bits
            ch_proba: Cluster head probability (for reference)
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

        # Energy model parameters for mobile network
        E_ELEC = ENERGY_CONSTANTS['E_ELEC']
        self.E_FS = ENERGY_CONSTANTS['E_FS']
        self.E_MP = ENERGY_CONSTANTS['E_MP']
        E_DA = ENERGY_CONSTANTS['E_DA']
        
        self.D0 = calculate_distance_threshold()
        self.E_RX = E_ELEC * packet_size
        
        # Energy calculation functions for mobile nodes
        self.free_space = lambda d: E_ELEC * packet_size + self.E_FS * packet_size * d**2
        self.multi_path = lambda d: E_ELEC * packet_size + self.E_MP * packet_size * d**4
        self.ch_multi_path = lambda d, num_packets: (E_ELEC + E_DA) * packet_size * num_packets + self.E_MP * packet_size * d**4

        # Initialize base station
        self.sink = Sink(env=self.env, network=self)
        
        # Initialize mobile sensor nodes with random initial positions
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

        logger.info(f"Dynamic LEACH-C network initialized: {N} mobile nodes in {dim_x}x{dim_y}m field")
        logger.info(f"Movement enabled: {movement}, Max movement: {m}m/round")

    def run_simulation(self):
        """Execute the complete dynamic network simulation."""
        logger.info("Starting dynamic LEACH-C simulation with mobile nodes...")
        self.env.run()
        self.metrics.set_ldn(self.max_rounds)
        self.metrics.set_rspi()
        logger.info("Dynamic LEACH-C simulation completed")

    def send_join_request(self, sender: Node, ch_id: int):
        """
        Send join request from mobile follower to mobile cluster head.
        
        Args:
            sender: Mobile node requesting to join cluster
            ch_id: Target mobile cluster head ID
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
            ch_id: Target mobile cluster head ID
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

    def send_CH_ID(self, node_id: int, message: Message):
        """
        Send cluster head assignment to specific mobile node.
        
        Args:
            node_id: Target mobile node ID
            message: Assignment message
        """
        if node_id < len(self.nodes):
            self.nodes[node_id].inbox['sink_message_channel'].put(message)

    def send_node_info_to_sink(self, message: Message):
        """
        Forward mobile node information to base station.
        
        Args:
            message: Mobile node information message
        """
        self.sink.nodes_messages.put(message)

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
    Run multiple dynamic LEACH-C simulations and analyze results.
    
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
    print(f"Dynamic LEACH-C Simulation Scenario")
    print(f"Parameters: l={packet_size}, p={p}, n={N}")
    print(f"Repetitions: {nb_rep}")
    print(f"{'='*60}")
    
    metrics_list = []
    
    # Run multiple dynamic LEACH-C simulations
    for rep in range(nb_rep):
        logger.info(f"Running dynamic LEACH-C simulation {rep+1}/{nb_rep}")
        
        network = DynamicLeachCNetwork(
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
    print(f"\nDynamic LEACH-C Results Summary ({nb_rep} runs):")
    print(f"First Muted Round: {np.mean(fmr_values):.1f} ± {np.std(fmr_values):.1f}")
    print(f"First Dead Node: {np.mean(fdn_values):.1f} ± {np.std(fdn_values):.1f}")
    print(f"Last Dead Node: {np.mean(ldn_values):.1f} ± {np.std(ldn_values):.1f}")
    print(f"Average DLBI: {np.mean(dlbi_values):.4f} ± {np.std(dlbi_values):.4f}")
    print(f"Average RSPI: {np.mean(rspi_values):.4f} ± {np.std(rspi_values):.4f}")
    
    # Generate performance plots
    plot_results(metrics_list, max_rounds, "Dynamic LEACH-C", packet_size, p, N)


def plot_results(metrics_list: List[Metrics], max_rounds: int, 
                algorithm: str, packet_size: int, p: float, N: int):
    """
    Generate performance visualization plots for dynamic centralized network.
    
    Args:
        metrics_list: List of metrics from multiple runs
        max_rounds: Maximum simulation rounds
        algorithm: Algorithm name for plot title
        packet_size: Packet size parameter
        p: Activity probability parameter
        N: Number of nodes parameter
    """
    nb_rep = len(metrics_list)
    
    # Calculate average metrics across dynamic LEACH-C runs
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

    # Create visualization for dynamic centralized network performance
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
    # Example dynamic LEACH-C simulation scenarios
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