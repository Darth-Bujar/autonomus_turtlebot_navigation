#!/usr/bin/env python3
"""
Simple path follower.

Always acts on the last received plan.
An empty plan means no action (stopping the robot).
"""

from __future__ import absolute_import, division, print_function
import rospy
import numpy as np
from ros_numpy import msgify, numpify
from tf.transformations import euler_from_quaternion, quaternion_from_euler
from tf2_py import TransformException
import tf2_ros
from threading import RLock
from timeit import default_timer as timer
import actionlib
from aro_msgs.msg import FollowPathAction, FollowPathFeedback, FollowPathResult, FollowPathGoal
from visualization_msgs.msg import Marker
from nav_msgs.msg import Path
from sensor_msgs.msg import PointCloud
from geometry_msgs.msg import Pose, Pose2D, Quaternion, Transform, TransformStamped, Twist, PoseStamped, Point
import random
import math

np.set_printoptions(precision=3)


def segment_point_dist(seg_start: np.ndarray, seg_end: np.ndarray, point: np.ndarray) -> float:
    """
    Returns distance of point from a segment.

    :param seg_start: x, y coordinates of segment beginning. Numpy 1D array 2x0.
    :param seg_end: x, y coordinates of segment end. Numpy 1D array 2x0.
    :param point: x, y coordinates of point. Numpy 1D array 2x0.

    :return: Euclidean distance between segment and point as float.
    """
    seg = seg_end - seg_start
    len_seg = np.linalg.norm(seg)

    if len_seg == 0: 
        return np.linalg.norm(seg_start - point)

    t = max(0.0, min(1.0, np.dot(point - seg_start, seg) / len_seg**2))
    proj = seg_start + t * seg 

    return np.linalg.norm(point - proj)


def point_slope_form(p1: np.ndarray, p2: np.ndarray):
    """
    Returns coefficients of a point-slope form of a line equation given by two points.

    :param p1: x, y coordinates of first point. Numpy 1D array 2x0.
    :param p2: x, y coordinates of second point. Numpy 1D array 2x0.

    :return: a, b, c (float): coefficients of a point-slope form of a line equation ax + by + c = 0.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    if dx != 0:
        return dy/dx, -1, -(dy/dx)*p1[0] + p1[1]
    else:
        return 1, 0, -p1[0]


def get_circ_line_intersect(p1: np.ndarray, p2: np.ndarray, circ_c: np.ndarray, circ_r: float) -> list:
    """
    Returns intersection points of a line given by two points
    and circle given by its center and radius.

    :param p1: x, y coordinates of point on the line. Numpy 1D array 2x0.
    :param p2: x, y coordinates of second point on the line. Numpy 1D array 2x0.
    :param circ_c: x, y coordinates of circle center. Numpy 1D array 2x0.
    :param circ_r: circle radius 

    :return:  x, y coordinates of intersection points, list of Numpy 1D array 2x0.
    """
    a, b, c = point_slope_form(p1, p2) # get point-slope form of line ax + by + c = 0

    # find intersection based on line and circle equation
    if b != 0: # line is not parallel to y axis
        const_t = circ_c[0]**2 + 2*circ_c[1]*c/b + circ_c[1]**2 + c**2/b**2 - circ_r**2
        lin_t = 2*a*c/b**2 + 2*circ_c[1]*a/b - 2*circ_c[0]
        quad_t = 1 + a**2/b**2
        x_vals = np.roots([quad_t, lin_t, const_t]) # find roots of quadratic equation
        y_vals = [-a/b*x - c/b for x in x_vals] # compute y from substitution in line eq.
    else: 
        const_t = c**2 + 2*circ_c[0]*c + circ_c[0]**2 + circ_c[1]**2 - circ_r**2
        lin_t = -2*circ_c[1]
        quad_t = 1
        y_vals = np.real(np.roots([quad_t, lin_t, const_t]))
        x_vals = [p1[0] for i in y_vals] # compute x from substitution in line eq.

    points = [[x_vals[i], y_vals[i]] for i in range(len(x_vals))] # intersection points
    return points


def line_point_dist(line_point_1: np.ndarray, line_point_2: np.ndarray, point: np.ndarray) -> float:
    """
    Returns distance of point from a line.

    :param line_point_1: x, y coordinates of first point on the line. Numpy 1D array 2x0.
    :param line_point_2: x, y coordinates of second point on the line. Numpy 1D array 2x0.
    :param point: x, y coordinates of a point. Numpy 1D array 2x0. 

    :return: Euclidean distance between line and point (float).
    """
    p = point - line_point_1
    v = line_point_2 - line_point_1
    return abs((v[0])*(p[1]) - (p[0])*(v[1])) / np.linalg.norm(v[:2])


def slots(msg):
    """
    Returns message attributes (slots) as list.

    :param msg: input ROS msg.

    :return: list of attributes of message (list).
    """
    return [getattr(msg, var) for var in msg.__slots__]


def tf_to_pose2d(tf: Transform) -> Pose2D:
    """
    Converts tf to Pose2D.

    :param tf: tf to be converted.

    :return: tf converted to geometry_msgs/Pose2D.
    """
    pose2 = Pose2D()
    pose2.x = tf.translation.x
    pose2.y = tf.translation.y
    rpy = euler_from_quaternion(slots(tf.rotation))
    pose2.theta = rpy[2]
    return pose2

def normalize_angle_symmetric(a: np.ndarray) -> np.ndarray:
    """Normalize the given angle(s) to [-pi, pi].

    :param a: The angle(s) to normalize.
    :return: The normalized angle(s).
    """
    # Code is taken from  HW 4
    if isinstance(a, np.ndarray) and a.size == 0:
        return a
    return np.mod(a + np.pi, 2 * np.pi) - np.pi

class PathFollower(object):
    def __init__(self):
        self.map_frame = rospy.get_param('~map_frame', 'icp_map')
        self.odom_frame = rospy.get_param('~odom_frame', 'odom')  # No-wait frame
        self.robot_frame = rospy.get_param('~robot_frame', 'base_footprint')  # base_footprint for simulation
        self.control_freq = rospy.get_param('~control_freq', 2.0)  # control loop frequency (Hz)
        assert 1.0 < self.control_freq <= 10.0
        # allowed distance from goal to be supposed reached
        self.goal_reached_dist = rospy.get_param('~goal_reached_dist', 0.2)
        # maximum distance from a path start to enable start of path following
        self.max_path_dist = rospy.get_param('~max_path_dist', 4.0)
        self.max_velocity = rospy.get_param('~max_velocity', 0.20)  # maximum allowed velocity (m/s)
        self.max_angular_rate = rospy.get_param('~max_angular_rate', 0.5)  # maximum allowed angular rate (rad/s)
        self.look_ahead = rospy.get_param('~look_ahead_dist', 1.00)  # look ahead distance for pure pursuit (m)
        # type of applied control_law approach PID/pure_pursuit
        self.control_law = rospy.get_param('~control_law', "pure_pursuit")
        assert self.control_law in ('PID', 'pure_pursuit')

        self.lock = RLock()
        self.path_msg = None  # FollowPathGoal message
        self.path = None  # n-by-3 path array
        self.path_frame = None  # string
        self.path_index = 0  # Path position index

        self.cmd_pub = rospy.Publisher('cmd_vel', Twist, queue_size=1)  # Publisher of velocity commands

        # Publisher of the lookahead point (visualization only)
        self.lookahead_point_pub = rospy.Publisher('/vis/lookahead_point', Marker, queue_size=1)
        self.path_pub = rospy.Publisher('/vis/path', Path, queue_size=2)
        self.waypoints_pub = rospy.Publisher('/vis/waypoints', PointCloud, queue_size=2)

        # initialize tf listener
        self.tf = tf2_ros.Buffer()
        self.tf_sub = tf2_ros.TransformListener(self.tf)

        # initialize action server
        self.action_server = actionlib.SimpleActionServer(
            'follow_path', FollowPathAction, execute_cb=self.control, auto_start=False)
        self.action_server.register_preempt_callback(self.preempt_control)
        self.action_server.start()

        rospy.loginfo('Path follower initialized.')

    def lookup_transform(self, target_frame: str, source_frame: str, time: rospy.Time,
                         no_wait_frame: str = None,
                         timeout: rospy.Duration = rospy.Duration.from_sec(0.0)) -> TransformStamped:
        """
        Returns transformation between two frames on specified time.

        :param target_frame: target frame (transform to)
        :param source_frame: source frame (transform from)
        :param time: reference time
        :param no_wait_frame: connection frame
        :param timeout: timeout for lookup transform

        :return: tf from source frame to target frame as TransformStamped
        """
        if no_wait_frame is None or no_wait_frame == target_frame:
            return self.tf.lookup_transform(target_frame, source_frame, time, timeout=timeout)

        tf_n2t = self.tf.lookup_transform(self.map_frame, self.odom_frame, rospy.Time())
        tf_s2n = self.tf.lookup_transform(self.odom_frame, self.robot_frame, time, timeout=timeout)
        tf_s2t = TransformStamped()
        tf_s2t.header.frame_id = target_frame
        tf_s2t.header.stamp = time
        tf_s2t.child_frame_id = source_frame
        tf_s2t.transform = msgify(Transform,
                                  np.matmul(numpify(tf_n2t.transform), numpify(tf_s2n.transform)))
        return tf_s2t

    def get_robot_pose(self, target_frame: str) -> Pose2D:
        """
        Returns robot's pose in the specified frame.

        :param target_frame: the reference frame

        :return: current position of the robot in the reference frame
        """
        t = timer()
        tf = self.lookup_transform(target_frame, self.robot_frame, rospy.Time(),
                                   timeout=rospy.Duration.from_sec(0.5), no_wait_frame=self.odom_frame)
        pose = tf_to_pose2d(tf.transform)
        return pose

    def clear_path(self):
        """
        Reinitializes path variables.
        """
        self.path_msg = None
        self.path = None
        self.path_index = 0

    def set_path_msg(self, msg: FollowPathGoal):
        """
        Initializes path variables based on received path request.

        :param msg containing header and required path (array of Pose2D)
        """
        with self.lock:
            if len(msg.poses) > 0:
                self.path_msg = msg
                self.path = np.array([slots(p) for p in msg.poses])
                self.path_index = 0 # path position index
                self.path_frame = msg.header.frame_id
            else:
                self.clear_path()

        self.path_received_time = rospy.Time.now()
        rospy.loginfo('Path received (%i poses).', len(msg.poses))

    def get_lookahead_point(self, pose: np.ndarray) -> np.ndarray:
        """
        Returns lookahead point used as a reference point for path following.

        :param pose: x, y coordinates and heading of the robot. Numpy 1D array 3x0

        :return: x, y coordinates of the lookahead point as Numpy 1D array 2x0
        """
        
        index = self.path_index
        last = len(self.path) - 1
        next_index = min(index + 1, last)
                
        goal = [np.inf, np.inf] # Set initial goal very high
        
        # Check if we need to move path index
        if np.linalg.norm(self.path[next_index][:2] - pose[:2]) < self.look_ahead and not(self.path_index == last):
            
            self.path_index += 1
            index += 1
            next_index = min(index + 1, last) # To prevent indexing issues
            
            #print(f"[---->] [---->] POINT VISITED -> {self.path_index} -> point: {self.path[next_index][:2]}")
        
        if index >= next_index:
            goal = self.path[last][:2]
            return goal


        curr_seg_start      = self.path[index][:2]
        curr_seg_end        = self.path[next_index][:2]
        
        # Find intersections with a circle
        intersections = get_circ_line_intersect(curr_seg_start[:2], 
                                                curr_seg_end[:2], 
                                                        pose[:2],
                                                self.look_ahead)

        if not intersections:
            
            print("DEBUG: NO valid intersections")
            
            # if (self.path_index == last):
            #     goal = self.path[last][:2]
                
            return goal 
        
        int_dist_to_end = []
        
        # Check which of valid solutiosn is closer to end position of the segment
        for intersec in intersections:
            
            int_dist_to_end.append(np.linalg.norm(curr_seg_end[:2] - intersec))
            
        # Find index of minimum valin in int_dist_to_end array and get the value by that index from valid_intersections array
        goal = np.squeeze(intersections[int_dist_to_end.index(min(int_dist_to_end))])
        
        #print(f'RESULT: int_1_dist_to_end {int_dist_to_end} -> goal {goal}')
        
        return goal

    def publish_path_visualization(self, path: FollowPathGoal):
        """
        Publishes a given path as sequence of lines and point cloud of particular waypoints.

        :param path: path to be visualized
        """
        if self.path_msg is None:
            return

        msg = PointCloud()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = rospy.get_rostime()

        path_msg = Path()
        path_msg.header.frame_id = self.map_frame
        path_msg.header.stamp = rospy.get_rostime()

        for p in path.poses:
            msg.points.append(Point(x=p.x, y=p.y, z=0.0))
            pose_stamped = PoseStamped()
            pose_stamped.pose.position = msg.points[-1]
            path_msg.poses.append(pose_stamped)

        self.waypoints_pub.publish(msg)
        self.path_pub.publish(path_msg)

    def publish_temporary_goal(self, goal_pose: np.ndarray):
        """
        Publishes a given pose as a red cicular marker.

        :param goal_pose: desired x, y coordinates of the marker in map frame. Numpy 1D array 2x0
        """
        msg = Marker()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = rospy.get_rostime()
        msg.id = 1
        msg.type = 2
        msg.action = 0
        msg.pose = Pose()
        msg.pose.orientation = Quaternion(0.0, 0.0, 0.0, 1.0)
        msg.pose.position = Point(goal_pose[0], goal_pose[1], 0.0)
        msg.color.r = 1.0
        msg.color.g = 0.0
        msg.color.b = 0.0
        msg.color.a = 1.0
        msg.scale.x = 0.05
        msg.scale.y = 0.05
        msg.scale.z = 0.01
        self.lookahead_point_pub.publish(msg)

    def send_velocity_command(self, linear_velocity: float, angular_rate: float):
        """
        Calls command to set robot velocity and angular rate.

        :param linear_velocity: desired forward linear velocity
        :param angular_rate: desired angular rate
        """
        msg = Twist()
        msg.angular.z = angular_rate
        msg.linear.x = linear_velocity
        self.cmd_pub.publish(msg)

    def control(self, msg: FollowPathGoal):
        """
        Callback function of action server. Starts the path following process.

        :param msg: msg containing header and required path (array of Pose2D)
        """
        rospy.loginfo('New control request obtained.')
        self.set_path_msg(msg)
        rate = rospy.Rate(self.control_freq)
        pose = np.array([0.0, 0.0, 0.0])

        self.publish_path_visualization(self.path_msg)

        if self.path_msg is None:
            rospy.logwarn('Empty path msg received.')
            rospy.loginfo('Empty path msg received.')
            print('Empty path msg received.')
            # TODO: implement correct reaction if empty path is received
            self.send_velocity_command(0, 0) # Just stop the robot I guess? 
            self.clear_path()

            if self.action_server.is_active():
                self.action_server.set_succeeded(FollowPathResult(Pose2D(pose[0], pose[1], 0)), text='Goal reached.')
            return

        # Main control loop.
        while True:
            t = timer()  # save current time

            rospy.loginfo_throttle(1.0, 'Following path.')
            pose = np.array([0.0, 0.0, 0.0])
            with self.lock:
                # get robot pose
                try:
                    if self.path_frame is None:
                        rospy.logwarn('No valid path received so far, returning zero position.')
                    else:
                        if self.path_msg is None:
                            pose_msg = self.get_robot_pose(self.path_frame)
                        else:
                            pose_msg = self.get_robot_pose(self.path_msg.header.frame_id)

                        pose = np.array(slots(pose_msg))

                except TransformException as ex:
                    rospy.logerr('Robot pose lookup failed: %s.', ex)
                    self.send_velocity_command(0.0, 0.0)
                    continue

                if self.path_msg is None:
                    rospy.logwarn('Path following was preempted. Leaving the control loop.')
                    self.send_velocity_command(0.0, 0.0)
                    return

                # get lookahead point
                goal = self.get_lookahead_point(pose)
                last = len(self.path_msg.poses) - 1

            if goal is None:
                self.send_velocity_command(0.0, 0.0)
                if self.action_server.is_active():
                    self.action_server.set_aborted(FollowPathResult(Pose2D(pose[0], pose[1], 0)), text='Distance too high.')
                return

            # publish visualization of lookahead point
            self.publish_temporary_goal(goal)

            # Position displacement (direction and Euclidean distance)
            goal_dir = goal - pose[:2]
            goal_dist = np.linalg.norm(goal_dir)
            
            last_point_dist = np.linalg.norm(self.path[-1][:2] - pose[:2])

            goal_reached = (last_point_dist <= self.goal_reached_dist) and (self.path_index == last)  # FIXME: replace by your code

            # Clear path and stop if the goal has been reached.
            if goal_reached:
                rospy.loginfo('Goal reached: %.2f m from robot (<= %.2f m) in %.2f s.',
                              goal_dist, self.goal_reached_dist, (rospy.Time.now() - self.path_received_time).to_sec())

                # TODO: react on situation when the robot has reached the goal
                itterations = 0
                
                while itterations < 50:
                    
                    self.send_velocity_command(0, self.max_angular_rate)
                    rospy.sleep(0.08)
        
                    itterations+=1
                    
                self.send_velocity_command(0, 0)

                with self.lock:
                    if self.action_server.is_active():
                        self.action_server.set_succeeded(FollowPathResult(Pose2D(pose[0], pose[1], 0)), text='Goal reached.')
                    self.send_velocity_command(0.0, 0.0)
                    self.clear_path()
                return

            goal_too_far = ((goal_dist > self.max_path_dist) and (self.path_index != 0) and (self.path_index != last))   # FIXME: replace by your code

            # Clear path and stop if the path is too far.
            if goal_too_far:
                rospy.logwarn('Distance to path %.2f m too high (> %.2f m).', goal_dist, self.max_path_dist)

                # TODO: react on situation when the robot is too far from the path


                with self.lock:
                    if self.action_server.is_active():
                        self.action_server.set_aborted(FollowPathResult(Pose2D(pose[0], pose[1], 0)), text='Distance too high.')
                    self.send_velocity_command(0.0, 0.0)
                    self.clear_path()
                return

            # TODO: apply control law to produce control inputs
            
            required_heading      = math.atan2((goal[1] - pose[1]), (goal[0] - pose[0]))
            require_turning_angle = normalize_angle_symmetric(required_heading - pose[2])
            require_turning_radius = (self.look_ahead**2) / (2 * goal_dist * math.sin(require_turning_angle)) #radius of a curve
            
            angular_rate = 0
            
            # Solve velocity
            if (abs(require_turning_angle) > math.pi / 4):
                velocity = 0
            else:
                velocity = self.max_velocity 
            
            # Solve angular rate
            if velocity > 0: # From the notes for the task. R is look ahead distance and it is the same
                angular_rate = (2 * velocity) / require_turning_radius
                            
            else: # when the speed is too low we gonna switch to this
                angular_rate = 100 * require_turning_angle # Just rotate as fast as possible no time to explain

            # apply limits on angular rate and linear velocity
            angular_rate = np.clip(angular_rate, - self.max_angular_rate, self.max_angular_rate)
            velocity = np.clip(velocity, 0.0, self.max_velocity)

            # Apply desired velocity and angular rate
            self.send_velocity_command(velocity, angular_rate)
            self.action_server.publish_feedback(FollowPathFeedback(Pose2D(pose[0], pose[1], 0), goal_dist))
            rospy.logdebug('Speed: %.2f m/s, angular rate: %.1f rad/s. (%.3f s), '
                           'pose = [%.2f, %.2f], goal = [%.2f, %.2f], time = %.2f',
                           velocity, angular_rate, timer() - t,
                           pose[0], pose[1], goal[0], goal[1], rospy.get_rostime().to_sec())
            rate.sleep()

    def preempt_control(self):
        """
        Preemption callback function of action server. Safely preempts the path following process.
        """
        with self.lock:

            # TODO: implement correct reaction on request to preempt the control
            self.send_velocity_command(0 ,0) # stop the robot
            pose_msg = self.get_robot_pose(self.path_frame)
            pose = np.array(slots(pose_msg))
            self.clear_path()

            if self.action_server.is_active():
                self.action_server.set_aborted(FollowPathResult(Pose2D(pose[0], pose[1], 0)), text='Control preempted.')

            rospy.logwarn('Control preempted.')

if __name__ == '__main__':
    rospy.init_node('path_follower', log_level=rospy.INFO)
    node = PathFollower()
    rospy.spin()
