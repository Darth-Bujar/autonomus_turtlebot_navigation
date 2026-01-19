#!/usr/bin/env python3

import numpy as np
import rospy
from scipy.ndimage import morphology
from nav_msgs.msg import OccupancyGrid, MapMetaData
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Pose2D
import tf2_ros
from aro_msgs.srv import GenerateFrontier, GenerateFrontierRequest, GenerateFrontierResponse
from aro_msgs.srv import PlanPath, PlanPathRequest, PlanPathResponse
from typing import Optional
import queue
from PIL import Image


invalid_pose = Pose2D(np.nan, np.nan, np.nan)
np.set_printoptions(threshold = np.inf)
np.set_printoptions(linewidth = np.inf)

def get_grid_position(pose2d: Pose2D, grid_info: MapMetaData) -> np.ndarray:

    return np.round(np.array([((pose2d.y - grid_info.origin.position.y) / grid_info.resolution), 
                              ((pose2d.x - grid_info.origin.position.x) / grid_info.resolution)]))


def grid_to_map_coordinates(position: np.ndarray, grid_info: MapMetaData) -> np.ndarray:
    
    pos = np.array([0.0000, 0.0000]) # to make sure it is allocated as float
    pos = position * grid_info.resolution
    return np.array([pos[0] + grid_info.origin.position.x,
                     pos[1] + grid_info.origin.position.y])

class grid_cell:
    uknown  = -1
    empty   = 0
        
class FrontierExplorer:
    
    def __init__(self):
        self.map_frame = rospy.get_param("~map_frame", "icp_map")
        self.robot_frame = rospy.get_param("~robot_frame", "base_footprint")
        self.robot_diameter = float(rospy.get_param("~robot_diameter", 0.6))
        self.min_frontier_size = rospy.get_param("~min_frontier_size", 3)
        self.occupancy_threshold = int(rospy.get_param("~occupancy_threshold", 90))

        # Helper variable to determine if grid was received at least once
        self.grid_ready = False
        self.stale_wfd = True  # True if WFD was not recomputed for the newest grid

        # You may wish to listen to the transformations of the robot
        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # Path planner can be utilized for improved distance heuristics
        #rospy.wait_for_service('plan_path')
        #self.plan_path = rospy.ServiceProxy('plan_path', PlanPath)

        self.vis_pub = rospy.Publisher('frontier_vis', MarkerArray, queue_size=2)
        self.vis_map_pub = rospy.Publisher('frontier_map', OccupancyGrid, queue_size=2)

        # The services and other variables are initialized once an occupancy grid has been received
        self.grf_service: Optional[rospy.ServiceProxy] = None
        self.gcf_service: Optional[rospy.ServiceProxy] = None
        self.gbv_service: Optional[rospy.ServiceProxy] = None
        self.grg_service: Optional[rospy.ServiceProxy] = None

        # TODO: you may wish to do initialization of other variables
        self.wfd = None  # TODO: implement WFD computation helper
        self.robot_position: Optional[np.ndarray] = None
        self.robot_vis_position: Optional[np.ndarray] = None
        self.resolution: Optional[float] = None
        self.occupancy_grid: Optional[np.ndarray] = None
        self.visibility_grid: Optional[np.ndarray] = None
        self.origin_pos: Optional[np.ndarray] = None
        self.vis_origin_pos: Optional[np.ndarray] = None
        self.grid_info: Optional[MapMetaData] = None
        self.vis_grid_info: Optional[MapMetaData] = None
        self.dialation_footprint = None

        # Subscribe to grids
        self.grid_subscriber = rospy.Subscriber('occupancy', OccupancyGrid, self.grid_cb)
        self.vis_grid_subscriber = rospy.Subscriber('visible_occupancy', OccupancyGrid, self.vis_grid_cb)
    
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
                
                neighbors.append((n_x, n_y))
        
        # print(f"Neighbours {neighbors}")
        return neighbors
    
        
    def is_obstacle(self, grid, point):
        return grid[point[0], point[1]] >= self.occupancy_threshold
        
    def is_empty(self, grid, point):
        return grid[point[0], point[1]] == grid_cell.empty
    
    def is_frontier(self, grid, point):
         
        ### THIS FUNCTION IS WRITTEN ACCORDING TO THE DEFINION OF THE FRONTIER CELL GIVEN IN:
        ### Brian Yamauchi, A Frontier-Based Approach for Autonomous Exploration
        result = False

        rows   = grid.shape[0] - 1
        cols   = grid.shape[1] - 1
        # print(f"Grid shape {rows} {cols}")
        # print(f"grid {grid}")
        # print(f'point {point}')
        
        # CELL SHOULD BE OPEN EG EMPTY according to 
        if not self.is_empty(grid, point):
            return result
              
        neighbours = self.get_neighbours(grid, point)
        
        for pose in neighbours:
            
            # check validity of the point coordinates
            # (actually they are cheked when they are found so it is a double check) TO DELETE:
            if((pose[0] < rows and pose[0] >= 0)
               and 
               (pose[1] < cols and pose[1] >= 0)):

                # Point is a frontier if it has at least one uknown cell around it
                if (grid[pose[0], pose[1]] == grid_cell.uknown):
                    result = True
                    
        return result
    
    def is_region_is_known(self, grid, region):
        
        result = False
        
        # At least one neighbour is open space mean that the region is known
        for point in region:
            
            if self.is_empty(grid, point):
                result = True

        return result

    def bfs(self, grid, pose):
        
        # To track the results easier but not nescessary because I am using different lists
        grid_closed_val     = -2
        frontier_closed_val = -3
        grid_open_val       = -4
        frontier_open_val   = -5
        
        # print("START BFS")
        frontiers = [] # actual list of frontiers (yes it is array not a list. It has .append and it is enough for me. Also it is faster :) ).
        
        # list of enqueued (put) points
        frontier_open   = np.zeros_like(grid)
        # list of dequeued (get) points
        frontier_closed = np.zeros_like(grid)
        
        # list of enqueued (put) points
        grid_open   = np.zeros_like(grid)
        # list of dequeued (get) points
        grid_closed = np.zeros_like(grid)
        
        # Queue pf the points
        outter_queue = queue.Queue()
        outter_queue.put(pose)
        
        # So we know we have queued the point
        grid_open[pose[0], pose[1]] = grid_open_val

        #OUTTER BFS
        while not outter_queue.empty():
            
            point = outter_queue.get()
            
            # We have already checked the point
            if grid_closed[point[0],point[1]] == grid_closed_val:
                continue
            
            # if we dont know the cell then find its neighbours
            point_neighbours = self.get_neighbours(grid,point)
            
            if self.is_frontier(grid, point):
                inner_queue  = queue.Queue()
                new_frontier = []
                inner_queue.put(point)
                # frontier_open[pose[0], pose[1]] = frontier_open_val
                grid_open[pose[0], pose[1]] = grid_open_val
                
                while not inner_queue.empty():
                    
                    frontier_point = inner_queue.get()
                    
                    if ((grid_closed[frontier_point[0],frontier_point[1]] == grid_closed_val) 
                        or 
                        (frontier_closed[frontier_point[0],frontier_point[1]] == frontier_closed_val)):
                        continue
                    
                    
                    frontier_point_neighbours = self.get_neighbours(grid, frontier_point)
                    if self.is_frontier(grid, frontier_point):
                        
                        new_frontier.append(frontier_point)
                        # print(f"new_frontier: {new_frontier}")
                        
                        # check points arround
                        for w in frontier_point_neighbours:
                            
                            if (not ((frontier_closed[w[0], w[1]] == frontier_closed_val)
                                        or
                                        (frontier_open[w[0], w[1]] == frontier_open_val)
                                        or
                                        (grid_closed[w[0], w[1]] == grid_closed_val))):
                                
                                inner_queue.put(w)
                                frontier_open[w[0], w[1]] = frontier_open_val
                    
                    frontier_closed[frontier_point[0],frontier_point[1]] = frontier_closed_val
                    
                # Save data of new frontiers
                frontiers.append(new_frontier)
                
                # This values has been confirmed to be a frontier. We are not processing them anymore
                for i in new_frontier:
                    grid_closed[i[0],i[1]] = grid_closed_val
            
            #if self.is_region_is_known(grid,point_neighbours): # Ensure that the only known region is scanned
                
            for v in point_neighbours:
                
                if (not ((grid_closed[v[0],v[1]] == grid_closed_val)
                        or
                        (grid_open[v[0],v[1]] == grid_open_val))):
                    
                    outter_queue.put(v)
                    grid_open[v[0],v[1]] = grid_open_val
                
            # We no longer want to check this point
            grid_closed[point[0],point[1]] = grid_closed_val

        # print("END BFS")
        
        
        # frontiers visualisation
        
        return frontiers
                                             
    def get_robot_footprint(self, grid_info):
        
        robot_diameter = self.robot_diameter
        robot_radius = np.ceil(robot_diameter/2)

        x = np.linspace(-robot_radius, robot_radius, robot_diameter/(1 * grid_info.resolution) + 4)
        y = np.linspace(-robot_radius, robot_radius, robot_diameter/(1 * grid_info.resolution) + 4)
        xx, yy = np.meshgrid(x, y)
        
        robot_footprint = (np.sqrt(xx**2 + yy**2))
        robot_footprint[robot_footprint < (robot_radius + grid_info.resolution)] = 0
        robot_footprint = ~robot_footprint.astype(bool)
        self.grid_info = grid_info
        # print(f"MESH: {robot_footprint}")
        return robot_footprint
                
    def get_inflated_grid_old(self, grid):
        
        occupancy_grid_local    = np.copy(self.occupancy_grid) # because of idiotic python behaviour
        occupancy_map_obstacles = np.copy(self.occupancy_grid)
        
        # simplify grid we donnt really need to know what is the probability
        occupancy_grid_local[occupancy_grid_local >= self.occupancy_threshold] = 100
        
        occupancy_grid_local[occupancy_grid_local == -1] = grid_cell.uknown
        occupancy_grid_local[np.logical_and(occupancy_grid_local > 0,occupancy_grid_local <= 20)] = 0
    
        inflated_grid = morphology.grey_dilation(occupancy_grid_local, footprint = self.dialation_footprint)
        
        # TODO: Careful, unknown space might also be an obstacle, and obstacles have priority! Merge inflated grids of occupied and unknown tiles afterwards in right order.
        inflated_grid[np.logical_and(inflated_grid == 0, occupancy_grid_local)] = 100
        
        return inflated_grid
    
    def compute_wfd(self):
        """ Run the Wavefront detector """
        rospy.loginfo('Finding frontiers')
        frontiers = []
        
        # print("Start computing WFD")
        
        # TODO: First, you should try to obtain the robots coordinates. You should have your dilation footprint ready by now.
        self.get_robot_coordinates()
        robot_pose = self.robot_position
        if robot_pose is None:
            print("Robot pose is None")
            return frontiers

        # TODO: Then, copy the occupancy grid into some temporary variable(s) and inflate the obstacles and unknown spaces using 'morphology.grey_dilation()'
        inflated_grid      = np.copy(self.occupancy_grid) # because of idiotic python behaviour
        obstacles_inflated = np.copy(self.occupancy_grid)
        uknown_inflated    = np.copy(self.occupancy_grid)
        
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
        uknown_inflated[uknown_inflated == 100] = -1
        
        # 3) merging two maps together
        inflated_grid[uknown_inflated == -1] = -1
        inflated_grid[obstacles_inflated == 100] = 100

        
        # TODO: Run the WFD algorithm - see the presentation slides for details on how to implement it
        frontiers = self.bfs(inflated_grid, robot_pose)
        self.publish_frontiers_vis(frontiers)
        if len(frontiers) == 0:
            rospy.logwarn("No frontier found.")
            
        # print("FINISHED computing WFD")
        return frontiers

    def publish_frontiers_vis(self, frontiers: np.ndarray):
        marker_array = MarkerArray()
        marker = Marker()
        marker.action = marker.DELETEALL
        marker.header.frame_id = self.map_frame
        marker_array.markers.append(marker)
        self.vis_pub.publish(marker_array)

        marker_array = MarkerArray()
        marker_id = 0
        for f in frontiers:
            # f_middle = int(np.mean(f))
            # fx = [f_middle[0] for f in frontiers]
            # fy = [f_middle[1] for f in frontiers]
            for i in range(len(f)):
                marker = Marker()
                marker.ns = 'frontier'
                marker.id = marker_id
                marker_id += 1
                marker.header.frame_id = self.map_frame
                marker.type = Marker.CUBE
                marker.action = 0
                marker.scale.x = self.resolution
                marker.scale.y = self.resolution
                marker.scale.z = self.resolution
                x, y = grid_to_map_coordinates(np.array([f[i][1], f[i][0]]), self.grid_info)
                marker.pose.position.x = x
                marker.pose.position.y = y
                marker.pose.position.z = 0
                marker.pose.orientation.x = 0
                marker.pose.orientation.y = 0
                marker.pose.orientation.z = 0
                marker.pose.orientation.w = 1
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0
                marker.color.a = 1.0
                marker_array.markers.append(marker)
        self.vis_pub.publish(marker_array)

    def get_random_frontier(self, request: GenerateFrontierRequest) -> GenerateFrontierResponse:
        """ Return random frontier """
        if self.stale_wfd:
             self.wfd = self.compute_wfd()
        frontiers = self.wfd
        if len(frontiers) == 0:
            return GenerateFrontierResponse(invalid_pose)
        
        index = np.random.randint(len(frontiers) - 1)
        frontier = frontiers[index]
        
        print(f"FRONTIER {frontier}")
        frontier_center = np.mean(frontier, axis = 0).astype(int)
        
        closest_point = lambda p_x, p_y: ((p_x[0] - p_y[0])**2 + (p_x[1] - p_y[1])**2)
        frontier_center = min(frontier, key=lambda co: closest_point(co, frontier_center))
        
        x, y = grid_to_map_coordinates(np.array([frontier_center[1], frontier_center[0]]), self.grid_info)

        response = GenerateFrontierResponse(Pose2D(x, y, 0.0))
        rospy.loginfo('Returning random frontier at ' + str(x) + ' ' + str(y))
        return response

    def get_closest_frontier(self, request: GenerateFrontierRequest) -> GenerateFrontierResponse:
        """ Return frontier closest to the robot """
        rospy.loginfo('Finding closest frontier.')
        if self.stale_wfd:
            self.wfd = self.compute_wfd()
        frontiers = self.wfd
        if len(frontiers) == 0:
            return GenerateFrontierResponse(invalid_pose)
        
        # TODO: compute the index of the closest frontier to the robot
        
        robot_pose = self.robot_position
        distance_to_frontier = []
        
        for f in frontiers:
            
            frontier_center = np.mean(f, axis = 0).astype(int)
            point = robot_pose - frontier_center
            distance_to_frontier.append(np.linalg.norm(point))
        
        # this is stupid to calculate it again but IDC anymore ;-;
        best_frontier_idx = np.argmin(np.array(distance_to_frontier))
        
        frontier_center = np.mean(frontier, axis = 0).astype(int)
        closest_point = lambda p_x, p_y: ((p_x[0] - p_y[0])**2 + (p_x[1] - p_y[1])**2)
        frontier_center = min(frontier, key=lambda co: closest_point(co, frontier_center))
        
        x, y = grid_to_map_coordinates(np.array([frontier_center[1], frontier_center[0]]), self.grid_info)
        response = GenerateFrontierResponse(Pose2D(x, y, 0.0))
        rospy.loginfo('Returning closest frontier at ' + str(x) + ' ' + str(y))
        
        return response

    def get_best_value_frontier(self, request: GenerateFrontierRequest) -> GenerateFrontierResponse:
        """ Return largest frontier """
        rospy.loginfo('Finding best value frontier.')
        if self.stale_wfd:
            self.wfd = self.compute_wfd()
        frontiers = self.wfd
        if len(frontiers) == 0:
            return GenerateFrontierResponse(invalid_pose)

        # TODO: compute the index of the best frontier to visit (largest, closest, something in between?)
        best_frontier_idx    = 0  
        robot_pose           = self.robot_position
        distance_to_frontier = []
        cost_list            = []
        
        for f in frontiers:
            
            frontier_center = np.mean(f, axis = 0).astype(int)
            frontier_center
            point = robot_pose - frontier_center
            distance_to_frontier.append(np.linalg.norm(point))
            
            # Minimum distance and highest length wll give the most negative number
            cost_list.append(np.linalg.norm(point) - len(f) / 3) 
        
        # this is stupid to calculate it again but IDC anymore ;-;
        best_frontier_idx = np.argmin(np.array(cost_list))
        frontier = frontiers[best_frontier_idx]
        
        frontier_center = np.mean(frontier, axis = 0).astype(int)
        
        closest_point = lambda p_x, p_y: ((p_x[0] - p_y[0])**2 + (p_x[1] - p_y[1])**2)
        frontier_center = min(frontier, key=lambda co: closest_point(co, frontier_center))
        
        frontier = frontiers[best_frontier_idx]
        
        #frontier_center = frontier.middle()
        #frontier_center = np.mean(frontier, axis = 0).astype(int)
        x, y = grid_to_map_coordinates(np.array([frontier_center[1], frontier_center[0]]), self.grid_info)
        # print(f"FRONTIER RESPONSE X {x} :: Y {y}")
        response = GenerateFrontierResponse(Pose2D(x, y, 0.0))
        rospy.loginfo('Returning best frontier at '+str(x)+' '+str(y))
        return response

    def get_random_goal(self, request: GenerateFrontierRequest) -> GenerateFrontierResponse:
        """ Return random empty cell in the grid """
        rospy.loginfo('Finding random goal position.')
        self.get_robot_coordinates()
        
        random_point_radius = 20 # so it is more then footprint
        
        
        robot_position = np.array([self.robot_position[1], self.robot_position[0]])
        goal_position = np.array([0, 0])
        
        

        # TODO: Get the coordinates of a random empty cell in grid (fallback behaviour)
        grid  = np.copy(self.occupancy_grid)
        grid  = np.where(grid == 0)
        goal_position = np.random.choice(grid)

        x, y = grid_to_map_coordinates(np.array([goal_position[1], goal_position[0]]), self.grid_info)
        response = GenerateFrontierResponse(Pose2D(x=x, y=y, theta=0.0))
        rospy.loginfo('Returning random position at .'+str(x)+' '+str(y))
        return response

    def get_robot_coordinates(self):
        """ Get the current robot position in the grid """
        # print("Get robot pose::::::")
        try:
            trans = self.tf_buffer.lookup_transform(self.map_frame, self.robot_frame, rospy.Time(), rospy.Duration(0.5))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            rospy.logwarn("Cannot get the robot position from "+self.map_frame+' to '+self.robot_frame)
            self.robot_position = None
            self.robot_vis_position = None
        else:
            self.robot_position = get_grid_position(trans.transform.translation, self.grid_info).astype(int)
            self.robot_vis_position = \
                get_grid_position(trans.transform.translation, self.vis_grid_info).astype(int)
            # print(f"Self robot position {self.robot_position} ON MAP\n{trans.transform.translation}\n GRID {self.grid_info}")
            # print(f"Check back transform {grid_to_map_coordinates(self.robot_position, self.grid_info)}")
        
        

    def extract_grid(self, msg):
        width, height, self.resolution = msg.info.width, msg.info.height, msg.info.resolution
        self.origin_pos = np.array([msg.info.origin.position.x, msg.info.origin.position.y])
        self.grid_info = msg.info
        self.occupancy_grid = np.reshape(msg.data, (height, width))

    def extract_vis_grid(self, msg):
        width, height = msg.info.width, msg.info.height
        self.vis_origin_pos = np.array([msg.info.origin.position.x, msg.info.origin.position.y])
        self.vis_grid_info = msg.info
        self.visibility_grid = np.reshape(msg.data, (height, width))

    def grid_cb(self, msg):
        
        self.extract_grid(msg)
        self.stale_wfd = True
        
        if not self.grid_ready:
            
            # TODO: Initialize the grid information
            
            # TODO: you may wish to do initialization of other variables

            # TODO: First, initialize obstacle inflation: create footprint for obstacle inflation using grey dilation.
            # TODO: Dilation footprint should depend on robot size and grid resolution. Take care to ceil the float values, better safe than sorry.
            self.dialation_footprint = self.get_robot_footprint(self.grid_info)
            
            # TODO: Refer to: https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_dilation.html
            
            # TODO: Finally, run initial WFD.
            # self.wfd       = self.compute_wfd()

            # Create services
            self.grf_service = rospy.Service('get_random_frontier', GenerateFrontier, self.get_random_frontier)
            self.gcf_service = rospy.Service('get_closest_frontier', GenerateFrontier, self.get_closest_frontier)
            self.gbv_service = rospy.Service('get_best_value_frontier', GenerateFrontier, self.get_best_value_frontier)
            self.grg_service = rospy.Service('get_random_goal_pose', GenerateFrontier, self.get_random_goal)
            self.grid_ready = True

    def vis_grid_cb(self, msg):
        self.extract_vis_grid(msg)


if __name__ == "__main__":
    rospy.init_node("frontier_explorer")
    fe = FrontierExplorer()
    rospy.spin()