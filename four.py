from dataclasses import dataclass, field
import numpy as np
from typing import Self, Optional
from enum import Enum
from settings import *
from network import Network
from scipy import stats
import heapq
import matplotlib.pyplot as plt
from collections import Counter

@dataclass
class TowTruck:
    available: bool = True
    return_time: float = 0.0

@dataclass
class TowTruckCompany:
    network: Network
    num_trucks: int
    location: int = field(init=False)
    tow_trucks: list[TowTruck] = field(init=False)
    speed: float = 80.0  # Tow truck speed in km/h

    def __post_init__(self):
        self.location = self.network.graph.nodes['2752332143']
        self.tow_trucks = [TowTruck() for _ in range(self.num_trucks)]

    def dispatch_if_possible(self, incident, link, sim_time: float) -> Optional[float]:
        self.update_trucks(sim_time)

        for truck in self.tow_trucks:
            if truck.available:
                dist = self.network.junction_distance(self.location, link.start)
                travel_time = dist / self.speed

                if incident.duration > travel_time:
                    truck.available = False
                    truck.return_time = sim_time + 2 * travel_time
                    return travel_time, sim_time + travel_time
                
    def update_trucks(self, sim_time: float):
        for truck in self.tow_trucks:
            if not truck.available and sim_time >= truck.return_time:
                truck.available = True


class VehicleType(Enum):
    CAR = 0
    TRUCK = 1

    @classmethod
    def random(cls) -> Self:
        '''
        Returns a random VehicleType.

        The types are distributed as follows:
         - CAR: 90%
         - TRUCK: 10% 
        '''
        a = [VehicleType.CAR.value, VehicleType.TRUCK.value]
        p = [PROP_VEHICLE_TYPE_CAR, PROP_VEHICLE_TYPE_TRUCK]

        return cls(np.random.choice(a=a, p=p))

    def max_speed(self) -> float:
        '''
        Returns the maximum speed of the vehicle type.
        '''
        match self:
            case VehicleType.CAR:
                return 100.0
            case VehicleType.TRUCK:
                return 80.0

@dataclass
class Vehicle:
    origin: str
    '''
    The junction identifier of the origin.
    '''

    destination: str
    '''
    The junction identifier of the destination.
    '''

    type: VehicleType
    '''
    The type of the vehicle.
    '''

    path: list[str]
    '''
    A list of junction identifiers representing the path
    the vehicle is taking. This path is usually the shortest
    path between the origin and destination.
    '''

    has_modern_navigation: bool
    '''
    Whether the vehicle has modern navigation.
    '''
    
    departure_time: Optional[float]
    '''
    The time at which the vehicle departed from its origin.
    '''

    path_index: int
    '''
    The path index of the junction which is the start of the current link.
    '''

    link_arrival_time: Optional[float]
    '''
    The expected time when the vehicle reaches the end of the current link.
    This variable is initialized when the vehicle departs.
    '''

    total_delay: float = 0
    '''
    The total delay the vehicle has had, caused by incidents.
    '''

    incidents_encountered: int = 0
    '''
    The number of incidents the vehicle has encoutered.
    '''

    @classmethod
    def random(cls, network: Network) -> Self:
        origin = network.random_junction()
        destination = network.random_junction(exclude=origin)
        type = VehicleType.random()
        path = network.shortest_path(origin, destination)
        has_modern_navigation = stats.bernoulli(PROP_MODERN_NAVIGATION).rvs() == 1
        path_index = 0
        departure_time = None
        link_arrival_time = None

        return cls(origin, destination, type, path, has_modern_navigation, departure_time, path_index, link_arrival_time)

    def recalculate_route(self, network: Network, incidents: list['Incident']):
        if not self.has_modern_navigation:
            return
        
        start = self.path[self.path_index]

        self.path = network.shortest_path_with_incidents(start, self.destination, self.max_speed(), incidents)
        self.path_index = 0

    def max_speed(self) -> float:
        return self.type.max_speed()
    
    def set_departure_time(self, time: float):
        self.departure_time = time

    def set_path_index(self, index: int):
        self.path_index = index

    def set_link_arrival_time(self, time: float):
        self.link_arrival_time = time

@dataclass
class Incident:
    start_time: float
    '''
    The time at which the incident starts.
    '''
    
    duration: float
    '''
    The duration of the incident.
    '''
    
    location: float
    '''
    The fraction of the length of the link where the incident is.
    '''

    link: 'Link' # we need to reference the type like this here
    '''
    The link the incident is on.
    '''

    @classmethod
    def random(cls, network: Network, start_time: float, links: dict[tuple[str, str], 'Link']) -> Self:
        duration = stats.expon(scale=INCIDENT_DURATION_SCALE).rvs()        
        start, end = network.random_link()
        location = 0.5 # TODO: how do we want to do this?
        link = links[(start, end)]

        return cls(start_time, duration, location, link)

@dataclass
class Link:
    start: str
    '''
    The junctions at the start of the link.
    '''

    end: str
    '''
    The junction at the end of the link.
    '''

    incident: Optional[Incident] = None
    '''
    The incident currently on this link.
    '''

    vehicles: list[Vehicle] = field(default_factory=list)
    '''
    The vehicles that are currently on this link.
    '''

class Event:
    time: float

    def __init__(self, time: float):
        self.time = time

    def get_time(self) -> float:
        return self.time
    
    def __lt__(self, other: Self):
        return self.get_time() < other.get_time()
    
class DepartureEvent(Event):
    vehicle: Vehicle

    def __init__(self, time: float, network: Network):
        super().__init__(time)
        self.vehicle = Vehicle.random(network)

class LinkFinishedEvent(Event):
    vehicle: Vehicle

    def __init__(self, time: float, vehicle: Vehicle):
        super().__init__(time)
        self.vehicle = vehicle

class IncidentStartedEvent(Event):
    incident: Incident

    # bit nasty passing around the links dictionary here, but it works for now..
    def __init__(self, time: float, network: Network, links: dict[tuple[int, int], 'Link']):
        super().__init__(time)

        self.incident = Incident.random(network, time, links)

class IncidentEndedEvent(Event):
    incident: Incident

    def __init__(self, time: float, incident: Incident):
        super().__init__(time)

        self.incident = incident

class HourEvent(Event):
    pass

class FutureEventSet:
    events: list[Event]

    def __init__(self):
        self.events = []

    def has_next(self) -> bool:
        return len(self.events) > 0

    def push_event(self, event: Event):
        heapq.heappush(self.events, (event.get_time(), event))
    
    def pop_event(self) -> Event:
        _, event = heapq.heappop(self.events)
        return event

class SimulationResults:
    vehicle_count: int
    travel_times: list[float]
    travel_times_truck: list[float]
    travel_times_car: list[float]
    travel_time_car_ab: list[float]
    route_length: list[float]

    current_delayed: int
    delayed_vehicles_per_hour: list[list[int]]

    current_incidents: int
    num_incidents: list[int]

    car_incidents: list[int]
    
    travel_time_without_delays: list[float]
    car_delays: list[float]

    def __init__(self):
        self.vehicle_count = 0
        self.travel_times = []
        self.travel_times_truck = []
        self.travel_times_car = []
        self.travel_time_car_ab = []
        self.current_delayed = 0
        self.delayed_vehicles_per_hour = [[]] * 24
        self.current_incidents = 0
        self.num_incidents = []
        self.car_incidents = []

        self.travel_time_without_delays = []
        self.car_delays = []

    def register_vehicle_arrived(self, time: float, vehicle: Vehicle):
        '''
        Register that a vehicle has arrived at its destination.
        '''
        travel_time = time - vehicle.departure_time

        self.vehicle_count = self.vehicle_count + 1
        self.travel_times.append(travel_time)
        
        self.car_incidents.append(vehicle.incidents_encountered)
        
        self.travel_time_without_delays.append(travel_time - vehicle.total_delay)
        self.car_delays.append(vehicle.total_delay)

        if vehicle.type == VehicleType.CAR:
            self.travel_times_car.append(travel_time)

            if vehicle.origin == CITY_A and vehicle.destination == CITY_B:
                self.travel_time_car_ab.append(travel_time)
        elif vehicle.type == VehicleType.TRUCK:
            self.travel_times_truck.append(travel_time)

    def avg_travel_time(self) -> float:
        return np.mean(self.travel_times)
    
    def avg_travel_time_truck(self) -> float:
        return np.mean(self.travel_times_truck)
    
    def avg_travel_time_car(self) -> float:
        return np.mean(self.travel_times_car)
    
    def avg_travel_time_car_ab(self) -> float:
        return np.mean(self.travel_time_car_ab)

    def register_delay(self, hour: int, n: int):
        self.current_delayed = self.current_delayed + n
        self.delayed_vehicles_per_hour[hour].append(self.current_delayed)

    def register_delay_exit(self, hour: int, n: int):
        self.current_delayed = self.current_delayed - n
        self.delayed_vehicles_per_hour[hour].append(self.current_delayed)

    def register_incident_start(self):
        self.current_incidents = self.current_incidents + 1
        self.num_incidents.append(self.current_incidents)

    def register_incident_ended(self):
        self.current_incidents = self.current_incidents - 1
        self.num_incidents.append(self.current_incidents)

class Simulation:
    t: float
    '''
    The current time in the simulation.
    '''

    network: Network
    '''
    The road network the cars travel along in the simulation.
    '''

    fes: FutureEventSet
    '''
    The future event set of the simulation.
    '''

    results: SimulationResults
    '''
    The results of the simulation.
    '''

    links: dict[tuple[str, str], Link]
    '''
    The links in the network.
    '''

    incidents: list[Incident]
    '''
    The current incidents in the network.
    '''

    def __init__(self):
        self.t = 0
        self.network = Network()
        self.fes = FutureEventSet()
        self.results = SimulationResults()
        self.links = {}
        self.incidents = []
        self.tow_company = TowTruckCompany(network=self.network, num_trucks=5)
        
        self._initialize_links()

    def _initialize_links(self):
        for (j1, j2) in self.network.get_links():
            link1 = Link(start=j1, end=j2)
            self.links[(j2, j1)] = link1

            link2 = Link(start=j2, end=j1)
            self.links[(j1, j2)] = link2

    def get_hour(self) -> int:
        return int(self.t) % 24

    def _generate_departure_event(self):
        '''
        Generates a new vehicle departure event and pushes it to the
        future event set.
        '''
        lam = VEHICLE_ARRIVE_RATES[self.get_hour()]
        dt = stats.expon(scale=1/lam).rvs()
        event = DepartureEvent(time=self.t + dt, network=self.network)
        
        self.fes.push_event(event)

    def _generate_incident_started_event(self):
        '''
        Generates a new incident started event and pushes it to the 
        future event set.
        '''
        lam = INCIDENT_RATES[self.get_hour()] / 30
        dt = stats.expon(scale=1/lam).rvs()
        
        event = IncidentStartedEvent(time=self.t + dt, network=self.network, links=self.links)
        self.fes.push_event(event)

    def _initialize(self):
        self._generate_departure_event()
        self._generate_incident_started_event()

        event = HourEvent(float(6))
        self.fes.push_event(event)

    def _calculate_link_arrival_time(self, vehicle: Vehicle) -> tuple[float, float]:
        '''
        Calculates the link arrival time of the vehicle.
        '''
        path_index = vehicle.path_index
        start, end = vehicle.path[path_index], vehicle.path[path_index + 1]
        length = self.network.junction_distance(start, end)

        mu = length / vehicle.max_speed()
        sigma = mu / 20

        incident_addition = 0
        link = self.links[(start, end)]
        if link.incident is not None:
            mu_time = length * link.incident.location / vehicle.max_speed()
            time_to_incident = stats.norm(mu_time, mu_time / 20).rvs()

            if time_to_incident < link.incident.start_time + link.incident.duration - self.t:
                incident_addition = link.incident.start_time + link.incident.duration - self.t

        return self.t + stats.norm(mu, sigma).rvs() + incident_addition, incident_addition

    def _handle_departure_event(self, event: DepartureEvent):
        vehicle = event.vehicle

        # Register the departure time of the vehicle
        vehicle.set_departure_time(self.t)

        # Recalculate the route
        vehicle.recalculate_route(self.network, self.incidents)

        path_index = vehicle.path_index
        link_start, link_end = vehicle.path[path_index], vehicle.path[path_index + 1]

        # Register the vehicle in the link
        link = self.links[(link_start, link_end)]
        link.vehicles.append(vehicle)

        # Calculate the arrival time at the end of the link.
        arrival_time, delay = self._calculate_link_arrival_time(vehicle)
        vehicle.set_link_arrival_time(arrival_time)

        if delay > 0:
            vehicle.incidents_encountered = vehicle.incidents_encountered + 1
            vehicle.total_delay = vehicle.total_delay + delay
            self.results.register_delay(self.get_hour(), 1)

        # Push the event
        link_event = LinkFinishedEvent(time=arrival_time, vehicle=vehicle)
        self.fes.push_event(link_event)

        # Push next car arrival.
        self._generate_departure_event()

    def _handle_link_finished_event(self, event: LinkFinishedEvent):
        vehicle = event.vehicle
        
        if self.t < vehicle.link_arrival_time:
            return
        
        path_index = vehicle.path_index

        # Deregister from the current link.
        cur_link = self.links[(vehicle.path[path_index], vehicle.path[path_index + 1])]
        cur_link.vehicles.remove(vehicle)

        path_index = path_index + 1
        vehicle.set_path_index(path_index)

        if path_index == len(vehicle.path) - 1:
            self.results.register_vehicle_arrived(self.t, vehicle)
            return

        vehicle.recalculate_route(self.network, self.incidents)
        path_index = vehicle.path_index

        new_link = self.links[(vehicle.path[path_index], vehicle.path[path_index + 1])]
        new_link.vehicles.append(vehicle)

        arrival_time, delay = self._calculate_link_arrival_time(vehicle)
        vehicle.set_link_arrival_time(arrival_time)

        if delay > 0:
            vehicle.incidents_encountered = vehicle.incidents_encountered + 1
            vehicle.total_delay = vehicle.total_delay + delay
            self.results.register_delay(self.get_hour(), 1)

        link_event = LinkFinishedEvent(time=arrival_time, vehicle=vehicle)
        self.fes.push_event(link_event)

    def _handle_incident_started_event(self, event: IncidentStartedEvent):
        incident = event.incident
        link = incident.link

        self.results.register_incident_start()

        # set incident on link and sim
        link.incident = incident
        self.incidents.append(incident)

        link_length = self.network.junction_distance(link.start, link.end)

        delay, dispatch_time = self.tow_company.dispatch_if_possible(incident, self.t, self.network)
        if (dispatch_time is None):
            delay = incident.duration

        link.incident.duration = delay
        incident.duration = delay

        cnt = 0
        for vehicle in link.vehicles:
            # We need to check if the car is past the location of the incident, if it is
            # then the car can simply travel along.
            dist_left = (vehicle.link_arrival_time - self.t) * vehicle.max_speed()
            if dist_left < link_length * incident.location:
                continue

            new_arrival_time = vehicle.link_arrival_time + incident.duration
            vehicle.set_link_arrival_time(new_arrival_time)

            vehicle.incidents_encountered = vehicle.incidents_encountered + 1
            vehicle.total_delay = vehicle.total_delay + incident.duration
            
            cnt = cnt + 1

            # We do not push another LinkFinished event here, since there are pushed
            # at the incident ended handler, since we need to model cars taking off there.

        self.results.register_delay(self.get_hour(), cnt)

        # Push incident finished event.
        finish_event = IncidentEndedEvent(self.t + incident.duration, incident)
        self.fes.push_event(finish_event)

        # Push the next incident
        self._generate_incident_started_event()

    def _handle_incident_ended_event(self, event: IncidentEndedEvent):
        incident = event.incident
        link = incident.link

        self.results.register_incident_ended()

        # Unlink the incident from the link
        link.incident = None
        self.incidents.remove(incident)

        # Gather information about the link.
        link_length = self.network.junction_distance(link.start, link.end)
        link_lanes = self.network.get_link_lanes((link.start, link.end))

        # Since the cars cannot jump to maximum speed all at once, we need to model this
        # using a Poison process.
        increment = 0
        count = 0
        for vehicle in link.vehicles:
            dist_left = (vehicle.link_arrival_time - incident.duration - self.t) * vehicle.max_speed()
            if dist_left < link_length * incident.location:
                # The car is past the incident, thus it does not need any increment of time.
                continue

            if increment > 0:
                new_arrival_time = vehicle.link_arrival_time + increment
                vehicle.set_link_arrival_time(new_arrival_time)

                vehicle.total_delay = vehicle.total_delay + increment

                link_event = LinkFinishedEvent(new_arrival_time, vehicle)
                self.fes.push_event(link_event)

            count = count + 1

            increment = increment + 1 / (3600 * link_lanes)

        self.results.register_delay_exit(self.get_hour(), count)

    def simulate(self) -> SimulationResults:
        self._initialize()

        while self.fes.has_next() and self.t < 24:
            event = self.fes.pop_event()
            self.t = event.get_time()

            if isinstance(event, DepartureEvent):
                self._handle_departure_event(event)
            elif isinstance(event, LinkFinishedEvent):
                self._handle_link_finished_event(event)
            elif isinstance(event, IncidentStartedEvent):
                self._handle_incident_started_event(event)
            elif isinstance(event, IncidentEndedEvent):
                self._handle_incident_ended_event(event)
            elif isinstance(event, HourEvent):
                self._generate_incident_started_event()

        return self.results

sim = Simulation()
results = sim.simulate()

print(results.vehicle_count)
print(results.avg_travel_time())
print(results.avg_travel_time_car())
print(results.avg_travel_time_car_ab())
print(results.avg_travel_time_truck())


#1
print(f'Mean travel time: {results.avg_travel_time()}')
print(f'Standard deviation: {np.std(results.travel_times)}')
plt.hist(results.travel_times)
plt.savefig('1aa.png')
plt.close()

print(f'Mean delay: {np.mean(results.car_delays)}')
print(f'Standard deviation: {np.std(results.car_delays)}')
plt.hist(results.car_delays)
plt.savefig('1ba.png')
plt.close()

plt.hist(results.car_incidents)
plt.savefig('1ca.png')
plt.close()

#2
total = []
for i in range(24):
    total = total + results.delayed_vehicles_per_hour[i]
print(Counter(total))

#3
plt.hist(results.num_incidents)
plt.savefig('3a.png')
plt.close()