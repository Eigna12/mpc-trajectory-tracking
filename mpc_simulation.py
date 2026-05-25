import numpy as np
import matplotlib.pyplot as plt
import casadi as ca


class MPCController:
    """基于CasADi的线性时变MPC控制器"""

    def __init__(self, dt=0.1, N=10, Q=None, R=None):
        self.dt = dt  # 离散时间步长
        self.N = N  # 预测时域
        self.Q = Q if Q is not None else np.diag([1.0, 1.0])  # 状态权重
        self.R = R if R is not None else np.diag([0.1])  # 控制权重

    def solve(self, x_current, x_ref_traj, u_ref_traj):
        """求解MPC优化问题，返回最优控制序列的第一个控制量"""
        # 状态和控制维度
        nx = 2  # [x, y]
        nu = 1  # [v] (简化为速度控制，方向固定)

        # 优化变量
        X = ca.SX.sym('X', nx, self.N + 1)  # 状态轨迹
        U = ca.SX.sym('U', nu, self.N)  # 控制输入

        # 初始状态约束
        obj = 0
        g = []
        g.append(X[:, 0] - x_current)

        # 建立优化问题
        for k in range(self.N):
            # 状态误差代价
            state_error = X[:, k] - x_ref_traj[:, k]
            obj += ca.mtimes([state_error.T, self.Q, state_error])
            # 控制代价
            control_error = U[:, k] - u_ref_traj[:, k]
            obj += ca.mtimes([control_error.T, self.R, control_error])
            # 动力学约束：x_{k+1} = x_k + dt * v_k * direction
            # 假设方向固定为参考轨迹的切线方向（简化模型）
            direction = np.array([np.cos(u_ref_traj[0, k] * self.dt),
                                  np.sin(u_ref_traj[0, k] * self.dt)])
            g.append(X[:, k + 1] - (X[:, k] + U[0, k] * self.dt * direction[:2]))

        # 终端代价
        state_error = X[:, self.N] - x_ref_traj[:, self.N]
        obj += ca.mtimes([state_error.T, self.Q * 10, state_error])

        # 构建优化问题
        opt_vars = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        nlp = {'x': opt_vars, 'f': obj, 'g': ca.vertcat(*g)}
        opts = {'ipopt.print_level': 0, 'print_time': 0}
        solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        # 设置边界
        lbx = -np.inf * np.ones(opt_vars.shape)
        ubx = np.inf * np.ones(opt_vars.shape)
        lbg = np.zeros(len(g))
        ubg = np.zeros(len(g))

        # 初始猜测
        x0 = np.zeros(opt_vars.shape)

        sol = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        opt_sol = sol['x'].full().flatten()

        # 提取第一个控制量
        u_opt = opt_sol[-(self.N * nu):]  # 控制变量在最后
        return u_opt[0]


def generate_reference_trajectory(t_total=10.0, dt=0.1):
    """生成8字形参考轨迹"""
    t = np.arange(0, t_total, dt)
    N = len(t)
    # 8字形轨迹 (Lissajous曲线)
    x_ref = 5 * np.sin(0.5 * t)
    y_ref = 3 * np.sin(t)
    # 速度（对x,y的导数）
    vx_ref = 2.5 * np.cos(0.5 * t)
    vy_ref = 3 * np.cos(t)
    v_ref = np.sqrt(vx_ref ** 2 + vy_ref ** 2)
    theta_ref = np.arctan2(vy_ref, vx_ref)

    return t, np.vstack([x_ref, y_ref]), v_ref, theta_ref


def simulate_pid(traj_x, traj_y, traj_theta, dt):
    """简单的PID跟踪仿真（用于对比）"""
    N = len(traj_x)
    x_pid = np.zeros(N)
    y_pid = np.zeros(N)
    v_pid = np.zeros(N)

    # PID控制器参数
    Kp = 0.8
    Ki = 0.1
    Kd = 0.2

    integral = 0.0
    prev_error = 0.0

    for i in range(1, N):
        # 计算当前位置到参考点的横向误差
        dx = traj_x[i] - x_pid[i - 1]
        dy = traj_y[i] - y_pid[i - 1]
        error = np.sqrt(dx ** 2 + dy ** 2)  # 简化：只控制距离

        integral += error * dt
        derivative = (error - prev_error) / dt
        v_pid[i] = Kp * error + Ki * integral + Kd * derivative
        v_pid[i] = np.clip(v_pid[i], 0, 5.0)  # 限幅

        # 运动学更新（假设方向始终对准参考点）
        theta = np.arctan2(dy, dx)
        x_pid[i] = x_pid[i - 1] + v_pid[i] * np.cos(theta) * dt
        y_pid[i] = y_pid[i - 1] + v_pid[i] * np.sin(theta) * dt

        prev_error = error

    return x_pid, y_pid


if __name__ == "__main__":
    print("=" * 60)
    print("MPC 轨迹跟踪仿真")
    print("=" * 60)

    dt = 0.1
    N = 10  # 预测时域

    # 生成参考轨迹
    t, traj, v_ref, theta_ref = generate_reference_trajectory(t_total=10.0, dt=dt)
    x_ref, y_ref = traj[0, :], traj[1, :]

    print("参考轨迹生成完成，开始MPC仿真...")

    # MPC仿真
    Q = np.diag([5.0, 5.0])
    R = np.diag([0.1])
    mpc = MPCController(dt=dt, N=N, Q=Q, R=R)

    x_mpc = np.zeros_like(x_ref)
    y_mpc = np.zeros_like(y_ref)
    v_mpc = np.zeros_like(x_ref)

    for i in range(len(t) - N - 1):
        x_current = np.array([x_mpc[i], y_mpc[i]])
        # 取未来N步的参考轨迹
        x_ref_future = np.array([x_ref[i:i + N + 1], y_ref[i:i + N + 1]])
        u_ref_future = v_ref[i:i + N + 1].reshape(1, -1)

        try:
            u_opt = mpc.solve(x_current, x_ref_future, u_ref_future)
        except:
            u_opt = v_ref[i]  # 求解失败时使用参考速度

        v_mpc[i] = u_opt
        # 运动学更新
        theta = theta_ref[i]
        x_mpc[i + 1] = x_mpc[i] + v_mpc[i] * np.cos(theta) * dt
        y_mpc[i + 1] = y_mpc[i] + v_mpc[i] * np.sin(theta) * dt

    print("MPC仿真完成，开始PID对比仿真...")

    # PID对比仿真
    x_pid, y_pid = simulate_pid(x_ref, y_ref, theta_ref, dt)

    print("PID仿真完成，生成结果图...")

    # 绘图对比
    plt.figure(figsize=(12, 10))

    # 轨迹对比
    plt.subplot(2, 2, 1)
    plt.plot(x_ref, y_ref, 'k--', label='Reference', linewidth=2)
    plt.plot(x_mpc, y_mpc, 'b-', label='MPC', linewidth=1.5)
    plt.plot(x_pid, y_pid, 'r-', label='PID', linewidth=1.5)
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('Trajectory Tracking Comparison')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')

    # 跟踪误差
    error_mpc = np.sqrt((x_ref - x_mpc) ** 2 + (y_ref - y_mpc) ** 2)
    error_pid = np.sqrt((x_ref - x_pid) ** 2 + (y_ref - y_pid) ** 2)

    plt.subplot(2, 2, 2)
    plt.plot(t, error_mpc, 'b-', label='MPC Error')
    plt.plot(t, error_pid, 'r-', label='PID Error')
    plt.xlabel('Time (s)')
    plt.ylabel('Tracking Error (m)')
    plt.title('Tracking Error Comparison')
    plt.legend()
    plt.grid(True)

    # 速度曲线
    plt.subplot(2, 2, 3)
    plt.plot(t, v_ref, 'k--', label='Reference Speed')
    plt.plot(t, v_mpc, 'b-', label='MPC Speed')
    plt.xlabel('Time (s)')
    plt.ylabel('Speed (m/s)')
    plt.title('Speed Profile - MPC')
    plt.legend()
    plt.grid(True)

    # 累计误差统计
    plt.subplot(2, 2, 4)
    metrics = ['Mean Error', 'Max Error', 'RMSE']
    mpc_stats = [np.mean(error_mpc), np.max(error_mpc), np.sqrt(np.mean(error_mpc ** 2))]
    pid_stats = [np.mean(error_pid), np.max(error_pid), np.sqrt(np.mean(error_pid ** 2))]

    x_axis = np.arange(len(metrics))
    width = 0.35
    plt.bar(x_axis - width / 2, mpc_stats, width, label='MPC')
    plt.bar(x_axis + width / 2, pid_stats, width, label='PID')
    plt.xticks(x_axis, metrics)
    plt.ylabel('Error (m)')
    plt.title('Error Statistics')
    plt.legend()
    plt.grid(True, axis='y')

    plt.tight_layout()
    plt.savefig('outputs/mpc_comparison.png', dpi=150)
    plt.show()

    print("仿真完成！结果图片已保存至 outputs/mpc_comparison.png")
    print(f"MPC 平均跟踪误差: {mpc_stats[0]:.4f} m")
    print(f"PID 平均跟踪误差: {pid_stats[0]:.4f} m")