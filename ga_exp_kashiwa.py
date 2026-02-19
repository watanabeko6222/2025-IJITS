import os
import pickle
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.crossover import Crossover
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.pntx import TwoPointCrossover, crossover_mask
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize
from pymoo.visualization.scatter import Scatter
from pyrecorder.recorder import Recorder
from pyrecorder.writers.video import Video
from pymoo.core.population import Population

from base_trial import BaseTrial, SensorPlacement
from core.map_constructor import BaseMap, GridMap, MipMap, Node
from core.moving_generator import MovingSimulator, TP_State
from select_route import GridMapRouteGenerator, MipMapRouteGenerator

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

plt.style.use("ggplot")
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 14

HISTORY = {
    "F": [],
    "X": [],
}


def run_trial(trial: BaseTrial):
    trial.run()
    loss = trial.metrics["prob_error"]["3.0s"]
    return loss


class BinaryEncoder:
    def __init__(
        self,
        map: BaseMap,
        route_generator: GridMapRouteGenerator | MipMapRouteGenerator,
        compute_cost: int,
        batch_size: int = 10,
        sensor_cost: dict[str, float] = {"LiDAR": 50, "Camera": 10, "Radar": 10},
    ):
        self.map = map
        self.route_generator = route_generator
        self.compute_cost = compute_cost
        self.node_id_list = self.map.nodes.keys()
        self.batch_size = batch_size
        self.sensor_cost = sensor_cost

        self.num_iter = 0
        self._generate_index_mapping()
        self._generate_moving_conditions()

    def _generate_index_mapping(self) -> None:
        """generate mapping from binary index to node id, sensor type and angle"""
        self.index_mapping: list[dict[str, int | SensorPlacement]] = []
        current_index = 0

        for node_id in self.node_id_list:
            node: Node = self.map.nodes[node_id]

            self.index_mapping.append(
                {
                    "index": current_index,
                    "sensor_placement": SensorPlacement(type_name="LiDAR", node_id=node_id, angle=0),
                }
            )
            current_index += 1

            for entrance_point in node.entrance_point_list:
                center2ep_angle = np.arctan2(entrance_point.y - node.center.y, entrance_point.x - node.center.x)
                self.index_mapping.append(
                    {
                        "index": current_index,
                        "sensor_placement": SensorPlacement(type_name="Camera", node_id=node_id, angle=center2ep_angle)
                    }
                )
                current_index += 1
                self.index_mapping.append(
                    {
                        "index": current_index,
                        "sensor_placement": SensorPlacement(type_name="Radar", node_id=node_id, angle=center2ep_angle)
                    }
                )
                current_index += 1

        self.n_vars = len(self.index_mapping)
    
    def _generate_moving_conditions(self):
        """generate moving conditions

        Args:
            num_samples (int): number of samples

        Returns:
            list[BaseTrial]: list of trial environments
        """
        self.route_lists =  []
        self.target_node_ids = []
        self.tp_types = []
        for _ in range(self.batch_size):
            route_list, target_node_id = self.route_generator.route_generate()
            tp_type = ["pedestrian", "cyclist", "automobile"][_ % 3]
            self.route_lists.append(route_list)
            self.target_node_ids.append(target_node_id)
            self.tp_types.append(tp_type)

    def _encode_binary(self, x: np.ndarray, num_samples: int) -> list[BaseTrial]:
        """encode binary input to trial environment

        Args:
            x (np.ndarray): binary vector of shape (n_vars, )

        Returns:
            BaseTrial: trial environment
        """
        assert x.shape[0] == self.n_vars, "The number of nodes does not match."
        sensor_placement_list = []

        for i, bit in enumerate(x):
            if bit == 1:
                sensor_placement_list.append(self.index_mapping[i]["sensor_placement"])

        trials = []
        for route_list, target_node_id, tp_type in zip(self.route_lists, self.target_node_ids, self.tp_types):
            start_node: Node = self.map.nodes[route_list[0]]
            tp_is_dangerous = False
            simulator = MovingSimulator(
                map=self.map,
                dt=0.1,
                init_state=TP_State(start_node.center.x, start_node.center.y, 0, 0),
                node_id_list=route_list,
                tp_type=tp_type,
                is_dangerous=tp_is_dangerous,
                is_connected=False,
            )
            trials.append(BaseTrial(simulator, sensor_placement_list, target_node_id=target_node_id))

        return trials

    def _encode_binary_to_cost(self, x: np.ndarray):
        """encode binary input to trial environment

        Args:
            x (np.ndarray): binary vector of shape (n_vars, )

        Returns:
            cost: cost of trial environment
        """
        assert x.shape[0] == self.n_vars, "The number of nodes does not match."
        cost = 0

        for i, bit in enumerate(x):
            if bit == 1:
                cost += self.sensor_cost[self.index_mapping[i]["sensor_placement"].type_name]
        return cost

    def generate_random_solution(self, cost: int) -> np.ndarray:
        x = np.zeros(self.n_vars)
        x_cost = 0
        iter = 0
        while x_cost < cost:
            iter += 1
            i = np.random.choice(np.where(x == 0)[0])
            if x_cost + self.sensor_cost[self.index_mapping[i]["sensor_placement"].type_name] <= cost:
                x[i] = 1
                x_cost += self.sensor_cost[self.index_mapping[i]["sensor_placement"].type_name]
            if iter > 1000:
                break
        return x

    def objective(self, x: np.ndarray) -> np.ndarray:
        """calculate loss function

        Args:
            x (np.ndarray): binary matrix of shape (n_vars, )

        Returns:
            loss (float): loss value
            cost (float): cost value
        """
        trials = self._encode_binary(x, num_samples=self.batch_size)
        cost = self._encode_binary_to_cost(x)
        
        losses = []
        
        with ProcessPoolExecutor() as executor:
            losses = list(executor.map(run_trial, trials))
            
        # for trial in trials:
        #     loss = run_trial(trial)
        #     losses.append(loss)
        
        loss = np.mean(losses)
        self.num_iter += 1
        logger.info(f"[{self.num_iter}/{self.compute_cost}] loss: {loss}, cost: {cost}")
        return loss, cost

    def viz_result(self, x_opt: np.ndarray, save_dir: str):
        """visualize the result

        Args:
            x_opt (np.ndarray): best input of shape (n_vars, )
        """
        trials = self._encode_binary(x_opt, num_samples=1)
        trial = trials[0]
        trial.run()
        trial.plot_all(show=False, save_dir=save_dir)
    
    def export_moving_conditions(self, save_dir: str):
        with open(os.path.join(save_dir, "travel_routes.txt"), mode="w") as f:
            for row in self.route_lists:
                f.write(",".join(map(str, row)) + "\n") 
        with open(os.path.join(save_dir, "target_nodes.txt"), mode="w") as f:
            for row in self.target_node_ids:
                f.write(str(row) + "\n") 
        with open(os.path.join(save_dir, "tp_types.txt"), mode="w") as f:
            for row in self.tp_types:
                f.write(row + "\n") 
        

class SensorPlacemantProblem(ElementwiseProblem):
    def __init__(self, n_vars: int, encoder: BinaryEncoder):
        super().__init__(n_var=n_vars, n_obj=2, n_constr=0, xl=0, xu=1)
        self.encoder = encoder

    def _evaluate(self, x, out, *args, **kwargs):
        """evaluate the objective function

        Args:
            X (np.ndarray): binary matrix of shape (n_vars, )
            out (dict): dictionary to store the output
        """
        loss, cost = self.encoder.objective(x)
        out["F"] = [loss, cost]


class ChunkedTwoPointCrossover(Crossover):
    def __init__(self, chunk_size=9, **kwargs):
        super().__init__(2, 2, **kwargs)
        self.chunk_size = chunk_size

    def _do(self, _, X, **kwargs):
        _, n_matings, n_var = X.shape
        n_chunks = n_var // self.chunk_size - 1
        M = np.full((n_matings, n_var), False)

        for i in range(n_matings):
            crossover_points = np.sort(np.random.choice(n_chunks, 2, replace=False))

            start = crossover_points[0] * self.chunk_size
            end = (crossover_points[1] + 1) * self.chunk_size

            M[i, start:end] = True
            
        Xp = crossover_mask(X, M)
        return Xp


class MyCallback(Callback):
    def __init__(self, save_dir) -> None:
        super().__init__()
        self.save_dir = save_dir
        self.gen = 1
        global HISTORY

    def notify(self, algorithm):
        HISTORY["F"].append(algorithm.pop.get("F"))
        pickle.dump(algorithm.pop.get("F"), open(os.path.join(self.save_dir, f"gen_{self.gen}_values.pkl"), "wb"))
        HISTORY["X"].append(algorithm.pop.get("X").astype(int))
        pickle.dump(algorithm.pop.get("X").astype(int), open(os.path.join(self.save_dir, f"gen_{self.gen}_solutions.pkl"), "wb"))

        logger.info(f"Generation {self.gen} completed.")
        self.gen += 1

if __name__ == "__main__":
    seed = 42
    np.random.seed(seed)
    
    save_dir = os.path.join(
        "plot", os.path.splitext(os.path.basename(__file__))[0], datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(save_dir, exist_ok=True)
    recoder_callback = MyCallback(save_dir=save_dir)
    logger.add(os.path.join(save_dir, "log.log"))
    start = time.time()

    grid_map = MipMap(config_dir_path="/home/iml-n-5/sim_2dEKF/core/config/kashiwa_3x3", link_width=5.5)
    route_generator = GridMapRouteGenerator(3, 3)
    pop_size = 8
    n_gen = 10
    compute_cost = pop_size * n_gen
    batch_size = 3
    assert batch_size % 3 == 0, "batch_size must be a multiple of 3."

    # === don't change below ===
    encoder = BinaryEncoder(
        map=grid_map,
        route_generator=route_generator,
        batch_size=batch_size,
        compute_cost=compute_cost,
    )
    n_vars = encoder.n_vars
    
    encoder.export_moving_conditions(save_dir)
    
    max_cost = encoder._encode_binary_to_cost(np.ones(n_vars))
    init_costs = np.arange(0, max_cost+1, (max_cost+1) / pop_size)
    init_costs = 10 * np.round(init_costs / 10)
    init_costs[0] = 0
    init_costs[-1] = max_cost
    init_pop = np.array([encoder.generate_random_solution(cost) for cost in init_costs])
    init_pop = init_pop.astype(int)

    problem = SensorPlacemantProblem(n_vars, encoder)
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=init_pop,
        crossover=TwoPointCrossover(prob=0.9),  # ChunkedTwoPointCrossover(chunk_size=9, prob=0.9),
        mutation=BitflipMutation(prob=1 / n_vars),
        eliminate_duplicates=True,
        callback=recoder_callback,
    )
    logger.info("Start optimization")
    res = minimize(
        problem,
        algorithm,
        ("n_gen", n_gen),
        seed=seed,
        verbose=False,
    )

    print("Best solution found: %s" % res.X.astype(int))
    print("Function value: %s" % res.F)

    # save the result
    all_solution = np.concatenate(HISTORY["X"]).astype(int)
    all_value = np.concatenate(HISTORY["F"])
    pickle.dump(all_solution, open(os.path.join(save_dir, "all_solutions.pkl"), "wb"))
    pickle.dump(all_value, open(os.path.join(save_dir, "all_values.pkl"), "wb"))
    pickle.dump(res.X.astype(int), open(os.path.join(save_dir, "opt_solutions.pkl"), "wb"))
    pickle.dump(res.F, open(os.path.join(save_dir, "opt_values.pkl"), "wb"))

    # plot the result
    final_plot = Scatter(title="Objective Space: Result", labels=["loss", "cost"], legend=True)
    for i, item in enumerate(HISTORY["F"]):
        final_plot.add(item, color="red", alpha=0.2, marker="x")
        final_plot.do()
    final_plot.add(res.F, color="blue", alpha=1.0, s=100, marker="*", label="Pareto Front")
    final_plot.do()
    final_plot.save(os.path.join(save_dir, "objective_space.png"))
    plt.close("all")

    # Visualize the result
    solutions = res.X.astype(int)
    for solution, value in zip(solutions, res.F):
        pareto_save_dir = os.path.join(save_dir, f"cost:{int(value[1])}-loss:{value[0]:.3f}")
        os.makedirs(pareto_save_dir, exist_ok=True)
        encoder.viz_result(solution, save_dir=pareto_save_dir)
        plt.close("all")

    logger.success(f"Total time: {time.time() - start:.3f} [sec]")
