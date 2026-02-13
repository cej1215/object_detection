#include "rclcpp/rclcpp.hpp"
#include "urc_bt/bt_fsm.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  rclcpp::NodeOptions options;
  auto node = std::make_shared<BtFsm>(options);

  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}

