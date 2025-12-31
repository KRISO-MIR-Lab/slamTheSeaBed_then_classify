#include <iostream>
#include <franka/robot.h>
#include <franka/exception.h>

int main() {
    try {
        // 로봇 IP 설정 (실제 로봇 IP로 변경)
        franka::Robot robot("172.16.0.2");

        // 로봇 상태 읽기 (단회성)
        franka::RobotState state = robot.readOnce();

        std::cout << "Robot connected!" << std::endl;
        std::cout << "Current Joint Positions (q1 ~ q7): " << std::endl;
        for (double q : state.q) {
            std::cout << q << " ";
        }
        std::cout << std::endl;

    } catch (const franka::Exception& e) {
        std::cerr << "Franka Exception: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}