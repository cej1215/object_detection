#pragma once

#include <string>
#include <cmath>

#include "rclcpp/rclcpp.hpp"

#include "geometry_msgs/msg/twist.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "action_msgs/msg/goal_status_array.hpp"

class BtFsm : public rclcpp::Node
{
public:
  explicit BtFsm(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  enum class State { WAIT_NAV_SUCCESS, SPIRAL_SEARCH, DETECT_STOP, ALIGN, APPROACH, DONE };

  // callbacks
  void onNavStatus(const action_msgs::msg::GoalStatusArray::SharedPtr msg);
  void onTarget(const std_msgs::msg::Float32MultiArray::SharedPtr msg);

  // main loop
  void tick();

  // state handlers
  void handleWaitNavSuccess();
  void handleSpiralSearch();
  void handleDetectStop();
  void handleAlign();
  void handleApproach();
  void handleDone();

  // fsm helpers
  bool isValidTransition(State from, State to) const;
  void setState(State next, const std::string & reason);

  // actions
  void publishStop();
  void setSpiralEnable(bool en); // spiral_cmd는 안 쓰지만, 혹시 켜져있을 수 있으니 false로 내려주는 용도
  void setLed(bool en);

  // target freshness
  bool targetFresh() const;

  // utils
  static std::string stateName(State s);
  static double clamp(double x, double lo, double hi);

private:
  // -------------------------
  // ROS interfaces
  // -------------------------
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr spiral_enable_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr led_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_debug_pub_;

  rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr nav_status_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr target_sub_;

  rclcpp::TimerBase::SharedPtr timer_;

  // -------------------------
  // topics / params
  // -------------------------
  std::string cmd_vel_topic_ = "/cmd_vel";
  std::string spiral_enable_topic_ = "/spiral/enable";
  std::string led_topic_ = "/led";
  std::string nav_status_topic_ = "/navigate_to_pose/_action/status";
  std::string target_topic_ = "/target/center_error_and_z";

  double lost_timeout_{2.5}; //0.25            // target fresh timeout [s]
  double alignment_threshold_{0.05};     // abs(e) <= th => aligned

  // -------------------------
  // state
  // -------------------------
  State state_{State::WAIT_NAV_SUCCESS};
  rclcpp::Time state_enter_time_;

  // -------------------------
  // wait(nav)
  // -------------------------
  struct {
    bool nav_succeeded{false};
    rclcpp::Time last_success_stamp;
  } wait_;

  // -------------------------
  // target cache
  // -------------------------
  bool has_target_{false};
  rclcpp::Time last_target_time_;
  double e_{0.0}; // center error
  double z_{0.0}; // distance

  // -------------------------
  // stop state config
  // -------------------------
  struct {
    rclcpp::Time enter_time;
    double settle_sec{2.0}; // detect_stop에서 몇초간 안정화를 둘지
  } stop_;

  // -------------------------
  // approach config
  // -------------------------
  struct {
    double v{0.15};
    double stop_distance_m{0.25}; // 기준 2m 이내
  } approach_;

  // -------------------------
  // spiral enable latch (외부 spiral_cmd 안전 OFF 용도)
  // -------------------------
  struct {
    bool enabled{false};
  } spiral_;

  // -------------------------
  // DONE config
  // -------------------------
  struct {
    bool led_on{false};
  } done_;

  // -------------------------
  // ✅ Spiral motion config (BtFsm이 직접 cmd_vel 생성)
  // -------------------------
  struct SpiralConfig {
    double v{0.20};        // linear speed [m/s]
    double R0{0.2};       // initial radius [m]
    double k{0.10};        // radius growth [m/s]
    double w_max{1.5};     // max yaw rate [rad/s]
    bool clockwise{true};  // true => negative yaw

    double R_stop{5.0};   // <0이면 정지조건 비활성
    bool done_logged{false};
    rclcpp::Time enter_time;
  } spiral_cfg_;
};

