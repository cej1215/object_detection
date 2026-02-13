#include "urc_bt/bt_fsm.hpp"

#include <chrono>
#include <functional>
#include <cmath>

using namespace std::chrono_literals;

BtFsm::BtFsm(const rclcpp::NodeOptions & options)
: rclcpp::Node("bt_fsm", options)
{
  // pubs
  cmd_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 10);
  spiral_enable_pub_ = this->create_publisher<std_msgs::msg::Bool>(spiral_enable_topic_, 10);
  led_pub_ = this->create_publisher<std_msgs::msg::Bool>(led_topic_, 10);
  state_debug_pub_ = this->create_publisher<std_msgs::msg::String>("/fsm/state", 10);

  // subs (nav status 구독 포함)
  nav_status_sub_ = this->create_subscription<action_msgs::msg::GoalStatusArray>(
    nav_status_topic_, 10,
    std::bind(&BtFsm::onNavStatus, this, std::placeholders::_1)
  );

  target_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
    target_topic_, 10,
    std::bind(&BtFsm::onTarget, this, std::placeholders::_1)
  );

  state_ = State::WAIT_NAV_SUCCESS;
  state_enter_time_ = now();

  // 시작 시 spiral은 꺼진 상태로(원하면)
  setSpiralEnable(false);

  timer_ = this->create_wall_timer(20ms, std::bind(&BtFsm::tick, this));
}

void BtFsm::onNavStatus(const action_msgs::msg::GoalStatusArray::SharedPtr msg)
{
  for (const auto & s : msg->status_list) {
    if (s.status == 4) { // SUCCEEDED
      if (!wait_.nav_succeeded) {
        RCLCPP_INFO(get_logger(), "[BtFsm] Nav SUCCEEDED(status=4) received.");
      }
      wait_.nav_succeeded = true;
      wait_.last_success_stamp = now();
      return;
    }
  }
}

void BtFsm::onTarget(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
{
  // nav 성공 전에는 타겟 들어와도 무시(원하면 유지)
  if (!wait_.nav_succeeded) return;

  if (msg->data.size() < 2) return;
  e_ = static_cast<double>(msg->data[0]);
  z_ = static_cast<double>(msg->data[1]);
  has_target_ = true;
  last_target_time_ = now();
}

void BtFsm::tick()
{
  // debug publish
  if (state_debug_pub_) {
    std_msgs::msg::String s;
    s.data = stateName(state_);
    state_debug_pub_->publish(s);
  }

  switch (state_) {
    case State::WAIT_NAV_SUCCESS: handleWaitNavSuccess(); break;
    case State::SPIRAL_SEARCH:    handleSpiralSearch();   break;
    case State::DETECT_STOP:      handleDetectStop();     break;
    case State::ALIGN:            handleAlign();          break;
    case State::APPROACH:         handleApproach();       break;
    case State::DONE:             handleDone();           break;
  }
}

bool BtFsm::isValidTransition(State from, State to) const
{
  switch (from) {
    case State::WAIT_NAV_SUCCESS: return (to == State::SPIRAL_SEARCH);
    case State::SPIRAL_SEARCH:    return (to == State::DETECT_STOP);
    case State::DETECT_STOP:      return (to == State::ALIGN) || (to == State::SPIRAL_SEARCH);
    case State::ALIGN:            return (to == State::APPROACH) || (to == State::SPIRAL_SEARCH);
    case State::APPROACH:         return (to == State::DONE) || (to == State::SPIRAL_SEARCH);
    case State::DONE:             return (to == State::DONE);
  }
  return false;
}

void BtFsm::setState(State next, const std::string & reason)
{
  if (next == state_) return;

  // 허용 전이만 통과
  if (!isValidTransition(state_, next)) {
    RCLCPP_WARN(get_logger(), "[FSM] BLOCKED %s -> %s (%s)",
                stateName(state_).c_str(), stateName(next).c_str(), reason.c_str());
    return;
  }

  RCLCPP_INFO(get_logger(), "[FSM] %s -> %s (%s)",
              stateName(state_).c_str(), stateName(next).c_str(), reason.c_str());

  state_ = next;
  state_enter_time_ = now();

  // 진입 액션(필요한 것만)
  if (state_ == State::DETECT_STOP) {
    stop_.enter_time = state_enter_time_;
    setSpiralEnable(false);
    publishStop(); // BtFsm이 제어권 잡는 구간: stop publish OK
  }
  if (state_ == State::DONE) {
    setSpiralEnable(false);
    publishStop();
  }
}

void BtFsm::handleWaitNavSuccess()
{
  // WAIT에서는 Nav2 cmd_vel과 충돌 방지 위해 /cmd_vel을 절대 publish하지 않음
  setSpiralEnable(false);

  if (!wait_.nav_succeeded) {
    return; // status=4 오기 전까지는 대기
  }

  // 이제부터 상태머신 시작
  has_target_ = false; // (선택) 이전 캐시 초기화
  done_.led_on = false;

  setState(State::SPIRAL_SEARCH, "nav succeeded -> start spiral");
}

void BtFsm::handleSpiralSearch()
{
  // 테스트 모드: spiral_cmd는 꺼두고, BtFsm이 직접 탱크턴 cmd_vel을 내림
  setSpiralEnable(false);

  const double test_turn_w = 0.1;  // 원하는 값으로
  geometry_msgs::msg::Twist cmd;
  cmd.angular.z = test_turn_w;     // 한 방향으로 계속 회전(탱크턴)
  cmd_pub_->publish(cmd);

  // 타겟 들어오면 다음 상태로
  if (targetFresh()) {
    publishStop(); // 감지 순간 일단 멈추고 넘어가고 싶으면 유지
    setState(State::DETECT_STOP, "target detected");
  }
}


void BtFsm::handleDetectStop()
{
  publishStop();
  setSpiralEnable(false);

  if (!targetFresh()) {
    // 타겟 잃었어도 "일단 멈춘 상태"는 유지하고, 그 다음 탐색으로 복귀
    publishStop();
    setState(State::SPIRAL_SEARCH, "target lost during stop");
    return;
  }

  const double dt = (now() - stop_.enter_time).seconds();
  if (dt >= stop_.settle_sec) {
    setState(State::ALIGN, "settle done");
  }
}

void BtFsm::handleAlign()
{
  setSpiralEnable(false);

  if (!targetFresh()) {
    publishStop();
    setState(State::SPIRAL_SEARCH, "target lost in align");
    return;
  }

  if (std::fabs(e_) <= alignment_threshold_) {
    publishStop();
    setState(State::APPROACH, "aligned");
    return;
  }

  const double turn_w = 0.3;
  geometry_msgs::msg::Twist cmd;
  cmd.linear.x = 0.0;
  cmd.angular.z = (e_ > 0.0) ? -turn_w : turn_w;
  cmd_pub_->publish(cmd);
}

void BtFsm::handleApproach()
{
  setSpiralEnable(false);

  if (!targetFresh()) {
    publishStop();
    setState(State::SPIRAL_SEARCH, "target lost in approach");
    return;
  }

  if (z_ <= approach_.stop_distance_m) {
    publishStop();
    setState(State::DONE, "reached stop distance");
    return;
  }

  geometry_msgs::msg::Twist cmd;
  cmd.linear.x = approach_.v;
  cmd.angular.z = 0.0;
  cmd_pub_->publish(cmd);
}

void BtFsm::handleDone()
{
  publishStop();
  setSpiralEnable(false);

  if (!done_.led_on) {
    setLed(true);
    done_.led_on = true;
  }
}

void BtFsm::publishStop()
{
  geometry_msgs::msg::Twist cmd;
  // default 0 -> stop
  cmd_pub_->publish(cmd);
}

void BtFsm::setSpiralEnable(bool en)
{
  if (spiral_.enabled == en) return;
  spiral_.enabled = en;

  std_msgs::msg::Bool m;
  m.data = en;
  spiral_enable_pub_->publish(m);
}

void BtFsm::setLed(bool en)
{
  std_msgs::msg::Bool m;
  m.data = en;
  led_pub_->publish(m);
}

bool BtFsm::targetFresh() const // 타겟 감지한 후 dt값 계산하여 타겟 유효한지 확인
{
  if (!has_target_) return false;
  const double dt = (this->now() - last_target_time_).seconds();
  return dt <= lost_timeout_;
}

std::string BtFsm::stateName(State s)
{
  switch (s) {
    case State::WAIT_NAV_SUCCESS: return "WAIT_NAV_SUCCESS";
    case State::SPIRAL_SEARCH:    return "SPIRAL_SEARCH";
    case State::DETECT_STOP:      return "DETECT_STOP";
    case State::ALIGN:            return "ALIGN";
    case State::APPROACH:         return "APPROACH";
    case State::DONE:             return "DONE";
  }
  return "UNKNOWN";
}

double BtFsm::clamp(double x, double lo, double hi)
{
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

