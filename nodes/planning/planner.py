#!/usr/bin/env python3

from __future__ import absolute_import, division, print_function
import rospy
import numpy as np
from queue import PriorityQueue
from typing import List
from scipy.ndimage import morphology
from nav_msgs.msg import OccupancyGrid, MapMetaData, Path
from geometry_msgs.msg import Pose2D, Pose, PoseStamped, Point, Quaternion
from visualization_msgs.msg import MarkerArray, Marker
from aro_msgs.srv import PlanPath, PlanPathRequest, PlanPathResponse
import tf2_ros
from dataclasses import dataclass, field
from typing import Any
from PIL import Image

"""
Here are imports that you will most likely need. However, you may wish to remove or add your own import.
"""


def get_grid_position(pose2d: Pose2D, grid_info: MapMetaData) -> np.ndarray:
    # print(f"IN:    get_grid_position {grid_info}\n POSE {pose2d}\n")
    # TODO convert the pose to grid position using grid origin and resolution
    # TODO note that grid is indexed as row-collumn, ie. mirrored from x-y of robot
    return (np.round(np.array([((pose2d.y - grid_info.origin.position.y) / grid_info.resolution), 
                               ((pose2d.x - grid_info.origin.position.x) / grid_info.resolution)])))



def grid_to_map_coordinates(position: np.ndarray, grid_info: MapMetaData) -> np.ndarray:
    # position is (2,) numpy array
    # TODO convert the grid position to map pose
    
    pos = np.array([0.0000, 0.0000]) # to make sure it is allocated as float
    pos = position * grid_info.resolution
    return np.array([pos[1] + grid_info.origin.position.x,
                     pos[0] + grid_info.origin.position.y])

class grid_cell:
    uknown   = -1
    empty    = 0
    obstacle = 100
    not_traversable = uknown
    
@dataclass(order=True)
class priority_queue_item:
    
    cost:   float # this should be first or priority doesnt work
    g:      float = field(compare = False)
    coords: list
    
    def __init__(self, cost:float, g:float, coords):
        self.cost   = cost
        self.g      = g
        self.coords = (int(coords[0]), int(coords[1]))

class PathPlanner:
    def __init__(self):
        # Initialize the node
        rospy.init_node("path_planner")

        self.robot_position = None
        self.grid = None
        self.grid_info = None
        self.origin_pos = None
        self.resolution = None
        # Helper variable to determine if grid was received at least once
        self.grid_ready = False

        self.map_frame = rospy.get_param("~map_frame", "icp_map")
        self.robot_frame = rospy.get_param("~robot_frame", "base_footprint")
        self.robot_diameter = float(rospy.get_param("~robot_diameter", 0.6))
        self.occupancy_threshold = int(rospy.get_param("~occupancy_threshold", 25))

        # You may wish to listen to the transformations of the robot
        self.tf_buffer = tf2_ros.Buffer()
        # Use the tfBuffer to obtain transformation as needed
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # Publishers for visualization
        self.path_vis_pub = rospy.Publisher('path', Path, queue_size=1)
        self.start_and_goal_vis_pub = rospy.Publisher('start_and_goal', MarkerArray, queue_size=1)

        # The services will be set up when the first occupancy grid message comes
        self.plan_publish_service = None
        self.plan_service = None

        # Subscribe to grid
        self.grid_subscriber = rospy.Subscriber('occupancy', OccupancyGrid, self.grid_cb)
        
        ### USER DEFINED
        self.dialation_footprint = None

        rospy.loginfo('Path planner initialized.')

    def publish_path(self, path_2d: List[Pose2D]):
        msg = Path()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = rospy.get_rostime()
        for waypoint in path_2d:
            pose = PoseStamped()
            pose.header.frame_id = self.map_frame
            pose.pose.position.x = waypoint.x
            pose.pose.position.y = waypoint.y
            pose.pose.position.z = 0
            msg.poses.append(pose)

        rospy.loginfo("Publishing plan.")
        self.path_vis_pub.publish(msg)

    def publish_start_and_goal(self, start: Pose2D, goal: Pose2D):
        msg = MarkerArray()
        m_start = Marker()
        m_start.header.frame_id = self.map_frame
        m_start.id = 1
        m_start.type = 2
        m_start.action = 0
        m_start.pose = Pose()
        m_start.pose.orientation = Quaternion(0.0, 0.0, 0.0, 1.0)
        m_start.pose.position = Point(start.x, start.y, 0.0)
        # m_start.points.append(Point(start.x, start.y, 0.0))
        m_start.color.r = 1.0
        m_start.color.g = 0.0
        m_start.color.b = 0.0
        m_start.color.a = 0.8
        m_start.scale.x = 0.1
        m_start.scale.y = 0.1
        m_start.scale.z = 0.001
        msg.markers.append(m_start)

        # goal marker
        m_goal = Marker()
        m_goal.header.frame_id = self.map_frame
        m_goal.id = 2
        m_goal.type = 2
        m_goal.action = 0
        m_goal.pose = Pose()
        m_goal.pose.orientation = Quaternion(0.0, 0.0, 0.0, 1.0)
        m_goal.pose.position = Point(goal.x, goal.y, 0.0) 
        # m_start.points.append(Point(start.x, start.y, 0.0))
        m_goal.color.r = 0.0
        m_goal.color.g = 1.0
        m_goal.color.b = 0.0
        m_goal.color.a = 0.8
        m_goal.scale.x = 0.1
        m_goal.scale.y = 0.1
        m_goal.scale.z = 0.001
        msg.markers.append(m_goal)
        rospy.loginfo("Publishing start and goal markers.")
        self.start_and_goal_vis_pub.publish(msg)

    def plan_path_and_publish(self, request: PlanPathRequest):
        response = self.plan_path(request)
        self.publish_path(response.path)
        return response
    
    def get_robot_footprint(self, grid_info):
        
        robot_diameter = self.robot_diameter
        robot_radius = np.ceil(robot_diameter/2)

        # It was agreed that it should be a little bit more then just a radius of the robot
        x = np.linspace(-robot_radius, robot_radius, np.ceil(robot_diameter/(1 * grid_info.resolution)) + 4)
        y = np.linspace(-robot_radius, robot_radius, np.ceil(robot_diameter/(1 * grid_info.resolution)) + 4)
        xx, yy = np.meshgrid(x, y)
        
        robot_footprint = (np.sqrt(xx**2 + yy**2))
        robot_footprint[robot_footprint < (robot_radius + grid_info.resolution)] = 0
        robot_footprint = ~robot_footprint.astype(bool)
        self.grid_info = grid_info
        # print(f"MESH: {robot_footprint}")
        return robot_footprint


    def get_neighbours(self, grid, pose):
        
        neighbors        = []
        map_x            = grid.shape[0] - 1
        map_y            = grid.shape[1] - 1
        neighbours_coord = [(1, 1), (1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (-1, 1), (1, -1)]
        
        for x, y in neighbours_coord:
            
            n_x = pose[0] + x
            n_y = pose[1] + y
            
            if (((0 <= n_y) and ( n_y < map_y))
                and 
                ((0 <= n_x) and (n_x < map_x))):
                
                point = priority_queue_item(np.inf, np.inf, (n_x, n_y))
                neighbors.append(point)
        
        # print(f"Neighbours {neighbors}")
        return neighbors
    
    def astar_heuristic_function(self, pose, goal):
        #calculate the distance from this point to the goal
        return (np.linalg.norm(pose - goal)) # TODO: Maybe not correct

    # def astar_cost_function(self, grid, point, start, goal):
    #     return (1 + # distance from the point to neighbour is always one
    #             self.astar_heuristic_function() + 
    #             ) # distance to gole
    
    def path_reconstruction(self, cell, visitied_points, start):
        
        result_path = [np.array(cell.coords)]
        print(visitied_points)
        
        point = cell.coords
        
        while point in visitied_points:
            
            print(f"cell {point}")
            
            point = visitied_points[point]
            result_path.append(np.array(point))
            
            #print("path ", result_path)
        
        # result_path.append(start)
        return result_path[::-1]

    def is_in_priority_queue(self, q: PriorityQueue, point: priority_queue_item):
        return any(point.coords == item.coords for item in q.queue)
    
    def find_close_empty_point(self, grid, position):
        pass
    
    def path_search(self, grid, start, goal):
        
        rospy.loginfo(f"PLANNER: {start} GOAL: {goal}")
        # We should use this type because there is no way to compare coordinates
        # PriorityQueue basically useless without it
        
        # check that goal is not in a occupied point
        print((f"PLANNER: {start} GOAL: {goal}"))

        
        start_node      = priority_queue_item(0, 0, start) # cost, g, coords
        goal_node       = priority_queue_item(0, 0, goal) # TODO: change it
        grid_closed_val = True
        
        # Init all needed lists
        # TODO: Using ordered queue however, is (meet PriorityQueue).
        open_list      = PriorityQueue()
        # TODO: Take care to utilize look-up grids for bools and cost values, storing visited points in list is NOT GOOD.
        closed_list    = np.zeros_like(grid, dtype=bool) 
        path           = []
        visited_points = {}
        g              = {}
        
        open_list.put(start_node)
        g[start_node.coords] = 0
        
        
        if grid[goal_node.coords[0],goal_node.coords[1]]== grid_cell.obstacle:
            rospy.logwarn(f"ASTAR:goal  ->>: {goal_node} IS occupied")
            for v in self.get_neighbours(grid, goal_node.coords):
                
                if grid[v.coords[0],v.coords[1]] != grid_cell.obstacle and grid[v.coords[0],v.coords[1]] != grid_cell.uknown:
                    goal_node = priority_queue_item(0, 0, v.coords)
                    rospy.logwarn(f"ASTAR: New goal found  ->>: {goal_node}")
                    break
                
        # if grid[start_node.coords[0],start_node.coords[1]]== grid_cell.obstacle:
        #     rospy.logwarn(f"ASTAR:start  ->>: {start_node} IS occupied")
        #     for v in self.get_neighbours(grid, goal_node.coords):
        #         if grid[v.coords[0],v.coords[1]] != grid_cell.obstacle and grid[v.coords[0],v.coords[1]] != grid_cell.uknown:
        #             goal_node = priority_queue_item(0, 0, v.coords)
        #             rospy.logwarn(f"ASTAR: New start found  ->>: {goal_node}")
        #             break
        
    
        # ASTAR itself
        while not open_list.empty():
            
            cell:priority_queue_item = open_list.get()
            #print(f" OPEN LIST !!!! {open_list.queue}")
            #print("Starting with cell", cell)
            # Mark sa already checked
            closed_list[cell.coords[0], cell.coords[1]] = grid_closed_val
            
            
            # if we found goal then we already have a path to it
            if cell.coords == goal_node.coords:
               #print("Path found")
                path = self.path_reconstruction(cell, visited_points, start_node.coords)
                break
            
            for v in self.get_neighbours(grid, cell.coords):
                
                #print(f"DEBUG:neighbours: ->> {v}")

                if ((closed_list[v.coords[0],v.coords[1]] == grid_closed_val)
                    or
                    (grid[v.coords[0],v.coords[1]] > grid_cell.empty)):
                    # or
                    # (grid[v.coords[0],v.coords[1]] == grid_cell.uknown)):
                    #print(f"V is grid closed or an obstacle {grid[v.coords[0],v.coords[1]]}")
                    continue
                
                # Distance from this point to start
                v.g =  cell.g + self.astar_heuristic_function(np.array(cell.coords), np.array(v.coords))
                #print(f"DEBUG:v.g: ->> {v.g}")
                if (not self.is_in_priority_queue(open_list, v)): # Add a point that hasn't been opened yet
                    
                    # Distance from the point to start + distance from te point to goal
                    v.cost = v.g + self.astar_heuristic_function(np.array(v.coords), np.array(goal_node.coords))
                    open_list.put(v)
                    
                elif (v.g >= g[v.coords]): # Do not add points that has higher score then actualy point
                    continue # TODO: Grid tiles could and should be explored repeatedly with updated cost.
                
                # cell is good enough to add
                visited_points[v.coords] = cell.coords
                g[v.coords] = v.g
                
                # print(f"DEBUG:g: ->> {g}")
                # print(f"DEBUG:visited_points: ->> {visited_points}")
                
        #print(f"Debug: path ->>: {path}")
        return path
    
    def plan_path(self, request: PlanPathRequest) -> PlanPathResponse:
        """ Plan and return path from the robot position to the requested goal """
        self.get_robot_coordinates()

        # Get the position of the goal (real-world)
        start_position = get_grid_position(request.start, self.grid_info)
        goal_position = get_grid_position(request.goal, self.grid_info)
        
        #rospy.logwarn(f"!! Grid position!! {goal_position}")
        
        self.publish_start_and_goal(request.start, request.goal)

        # check that start and goal positions are inside the grid. These checks are for row-collumn indexing.
        if start_position[0] < 0 or start_position[1] < 0:
            rospy.logwarn(
                "WARNING: start grid position is negative. [x,y]=[{:f},{:f}]. Returning an empty trajectory.".format(
                    start_position[0], start_position[1]))
            response = PlanPathResponse([])
            return response

        if goal_position[0] < 0 or goal_position[1] < 0:
            rospy.logwarn(
                "WARNING: goal grid position is negative. [x,y]=[{:f},{:f}]. Returning an empty trajectory.".format(
                    goal_position[0], goal_position[1]))
            response = PlanPathResponse([])
            return response

        if start_position[1] > self.grid.shape[1] or start_position[0] > self.grid.shape[0]:
            rospy.logwarn(
                "WARNING: goal grid position is outside the grid. [x,y]=[{:f},{:f}], grid shape [{:f},{:f}]. "
                "Returning an empty trajectory.".format(
                    start_position[0], start_position[1], self.grid.shape[1], self.grid.shape[0]))
            response = PlanPathResponse([])
            return response

        if goal_position[1] > self.grid.shape[1] or goal_position[0] > self.grid.shape[0]:
            rospy.logwarn(
                "WARNING: goal grid position is outside the grid. [x,y]=[{:f},{:f}], grid shape [{:f},{:f}]. "
                "Returning an empty trajectory.".format(
                    goal_position[1], goal_position[0], self.grid.shape[1], self.grid.shape[0]))
            response = PlanPathResponse([])
            return response

        # TODO: Copy the occupancy grid into some temporary variable and inflate the obstacles depending on robot size.
        inflated_grid      = np.copy(self.grid) # because of idiotic python behaviour
        obstacles_inflated = np.copy(self.grid)
        uknown_inflated    = np.copy(self.grid)
        robot_grid         = np.zeros(self.grid.shape)

        # TODO: Make sure you take into account unknown grid tiles as non-traversable and also inflate those.
        # 1) Inflate obstacles space:
        
        # everything over this treshold is an obstacle for sure
        obstacles_inflated[obstacles_inflated >= self.occupancy_threshold] = 100
        
        # And we dont care about anything else because it is an obstacle map
        # At this point we have a map of only obstacles
        obstacles_inflated[obstacles_inflated < self.occupancy_threshold] = 0
        
        obstacles_inflated = morphology.grey_dilation(obstacles_inflated, footprint = self.dialation_footprint)
        
        # 2) Inflate uknown spaces
        
        # everything over this treshold is an obstacle for sure
        uknown_inflated[uknown_inflated > -1] = 0
        
        # Because seems liek filter does not react to -1
        uknown_inflated[uknown_inflated == -1] = 100
        uknown_inflated = morphology.grey_dilation(uknown_inflated, footprint = self.dialation_footprint)
        # uknown_inflated[uknown_inflated == 100] = -1
        
        # 3) merging two maps together
        inflated_grid[uknown_inflated == 100] = 100
        inflated_grid[obstacles_inflated == 100] = 100
        
        # 4) Exclude tobot position from obstacle 
        robot_grid[self.robot_position[0], self.robot_position[1]] = 100
        robot_grid = morphology.grey_dilation(robot_grid, footprint = self.dialation_footprint)
        
        # # merging two maps together
        inflated_grid[uknown_inflated != 0] = 100
        inflated_grid[robot_grid == 100] = 0
        
        # img = Image.fromarray(inflated_grid.astype(np.uint8))
        # img.save("plan_grid.png")
        
        # TODO: Compute the path using A* and euclidean distance.
        path = []
        path = self.path_search(inflated_grid, start_position, goal_position)

        # TODO: Submitting badly optimized code will lead to failed evaluations during semestral work simulation.

        real_path = [Pose2D(pos[0], pos[1], 0) for pos in
                     [grid_to_map_coordinates(waypoint, self.grid_info) for waypoint in path]]
        response = PlanPathResponse(real_path)
        print(f"real_path {real_path}")
        return response

    def get_robot_coordinates(self):
        """ Get the current robot position in the grid """
        try:
            trans = self.tf_buffer.lookup_transform(self.map_frame, self.robot_frame, rospy.Time(), rospy.Duration(0.5))
        except Exception as e:
            rospy.logwarn("Cannot get the robot position! {}".format(e))
            self.robot_position = None
        else:
            self.robot_position = get_grid_position(trans.transform.translation, self.grid_info).astype(np.int)

    def extract_grid(self, msg):
        width, height, self.resolution = msg.info.width, msg.info.height, msg.info.resolution
        self.origin_pos = np.array([msg.info.origin.position.x, msg.info.origin.position.y])
        self.grid_info  = msg.info
        self.grid       = np.reshape(msg.data, (height, width))

    def grid_cb(self, msg):
        self.extract_grid(msg)
        
        if not self.grid_ready:
            # TODO you can configure various dilation and grid parameters here
            self.dialation_footprint = self.get_robot_footprint(self.grid_info)
            
            # Create services
            self.plan_publish_service = rospy.Service('plan_path_publish', PlanPath, self.plan_path_and_publish)
            self.plan_service = rospy.Service('plan_path', PlanPath, self.plan_path)
            self.grid_ready = True


if __name__ == "__main__":
    pp = PathPlanner()

    rospy.spin()
