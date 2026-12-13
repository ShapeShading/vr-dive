//
//  ContentView.swift
//  vr-dive
//
//  Created by chen on 2025/11/21.
//

import Observation
import RealityKit
import SwiftUI

struct ContentView: View {
  @Environment(AppModel.self) private var appModel

  var body: some View {
    VStack(spacing: 24) {
      HStack(alignment: .bottom, spacing: 20) {
        PatternMenuView(model: appModel.patternMenuModel)
        ToggleImmersiveSpaceButton()
      }
      ControlButtonsView(model: appModel.patternMenuModel, gameManager: appModel.gameManager)
    }
    .padding(.horizontal, 28)
    .padding(.vertical, 32)
    .frame(maxWidth: 1_180, minHeight: 560)
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
  }
}

struct PatternMenuView: View {
  @Bindable var model: PatternMenuModel

  private var nextPattern: VisualPatternKind {
    let all = VisualPatternKind.allCases
    let idx = all.firstIndex(of: model.selectedPattern) ?? 0
    return all[(idx + 1) % all.count]
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      Text("图案切换")
        .font(.headline)

      HStack(spacing: 10) {
        Picker("当前图案", selection: $model.selectedPattern) {
          ForEach(VisualPatternKind.allCases) { pattern in
            Text(pattern.displayName).tag(pattern)
          }
        }
        .pickerStyle(.menu)

        Button(action: { model.selectedPattern = nextPattern }) {
          VStack(spacing: 1) {
            Image(systemName: "chevron.right")
              .font(.caption.weight(.semibold))
            Text(nextPattern.displayName)
              .font(.system(size: 9))
              .lineLimit(1)
          }
          .frame(minWidth: 64)
        }
        .buttonStyle(.bordered)
      }
    }
    .frame(minWidth: 360, maxWidth: .infinity, alignment: .leading)
  }
}

struct ControlButtonsView: View {
  @Bindable var model: PatternMenuModel
  var gameManager: GameManager

  var body: some View {
    VStack(spacing: 18) {
      HStack(spacing: 18) {
        Button(action: {
          if model.selectedPattern == .gyirongDebrisFlow
            || model.selectedPattern == .worldMap
            || model.selectedPattern == .starsea
          {
            gameManager.resetNavigation()
          }
          model.reset()
        }) {
          Label("Reset", systemImage: "arrow.counterclockwise")
        }
        .buttonStyle(.bordered)

        Button(action: {
          model.isPaused.toggle()
        }) {
          Label(
            model.isPaused ? "Resume" : "Pause",
            systemImage: model.isPaused ? "play.fill" : "pause.fill")
        }
        .buttonStyle(.bordered)

        Button(action: {
          model.toggleSpeed()
        }) {
          Label(
            model.speedMultiplier > 1.0 ? "x5" : "x1",
            systemImage: model.speedMultiplier > 1.0 ? "hare.fill" : "tortoise.fill")
        }
        .buttonStyle(.bordered)

        Button(action: {
          gameManager.togglePatternNavigation()
        }) {
          Label(
            gameManager.isPatternNavigationActive ? "箱内移动 ON" : "箱内移动 OFF",
            systemImage: gameManager.isPatternNavigationActive
              ? "scope" : "scope")
        }
        .buttonStyle(.bordered)
        .tint(gameManager.isPatternNavigationActive ? .blue : nil)
      }

      if model.selectedPattern == .rayMarchingDemo {
        Button(action: {
          model.cycleRayMarchingProbeDimTarget()
        }) {
          Label(model.rayMarchingProbeDimTarget.buttonTitle, systemImage: "circle.lefthalf.filled")
        }
        .buttonStyle(.bordered)
      }

      if model.selectedPattern == .infiniteMandelbulbZoom {
        VStack(alignment: .leading, spacing: 10) {
          HStack {
            VStack(alignment: .leading, spacing: 2) {
              Text("无限 Mandelbulb 缩放")
                .font(.headline)
              Text("每一层都会重定位局部坐标，避免极深缩放时丢失浮点精度")
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            Spacer()
            Button {
              model.infiniteZoomDirection *= -1
            } label: {
              Label(
                model.infiniteZoomDirection > 0 ? "Zoom In" : "Zoom Out",
                systemImage: model.infiniteZoomDirection > 0
                  ? "arrow.down.right.and.arrow.up.left"
                  : "arrow.up.left.and.arrow.down.right")
            }
            .buttonStyle(.bordered)
          }

          HStack(spacing: 14) {
            Text("速度")
            Slider(value: $model.infiniteZoomRate, in: 0.02...0.32)
            Text(String(format: "%.2f", model.infiniteZoomRate))
              .font(.system(.caption, design: .monospaced))
              .frame(width: 36, alignment: .trailing)

            Picker("画质", selection: $model.infiniteZoomQuality) {
              ForEach(InfiniteZoomQuality.allCases) { quality in
                Text(quality.displayName).tag(quality)
              }
            }
            .pickerStyle(.segmented)
            .frame(width: 230)
          }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
      }

      if model.selectedPattern == .huashan {
        VStack(alignment: .leading, spacing: 8) {
          Text("华山点比例")
            .font(.headline)

          HStack(spacing: 14) {
            Button(action: {
              model.adjustHuashanSampleRatio(by: -0.05)
            }) {
              Label("减少 5%", systemImage: "minus")
            }
            .buttonStyle(.bordered)

            Text(model.huashanSampleRatioPercentText)
              .font(.system(.body, design: .monospaced).weight(.semibold))
              .frame(minWidth: 52)

            Button(action: {
              model.adjustHuashanSampleRatio(by: 0.05)
            }) {
              Label("增加 5%", systemImage: "plus")
            }
            .buttonStyle(.bordered)
          }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
      }

      if model.selectedPattern == .simoneOrbit3D {
        HStack(alignment: .top, spacing: 24) {
          VStack(alignment: .leading, spacing: 10) {
            Text("3D Simone Orbit")
              .font(.headline)

            Text(model.simoneOrbit3DPrincipleText)
              .font(.caption)
              .foregroundStyle(.secondary)

            Picker("参数预设", selection: $model.simoneOrbit3DPreset) {
              ForEach(SimoneOrbit3DPreset.allCases) { preset in
                Text(preset.pickerTitle).tag(preset)
              }
            }
            .pickerStyle(.menu)

            HStack(spacing: 10) {
              Button {
                model.simoneOrbit3DPreset = model.simoneOrbit3DPreset.previous()
              } label: {
                Label("上一个", systemImage: "chevron.left")
              }
              .buttonStyle(.bordered)

              Button {
                model.simoneOrbit3DPreset = model.simoneOrbit3DPreset.next()
              } label: {
                Label("下一个", systemImage: "chevron.right")
              }
              .buttonStyle(.bordered)
            }
          }
          .frame(maxWidth: .infinity, alignment: .leading)

          VStack(alignment: .leading, spacing: 10) {
            let params = model.simoneOrbit3DPreset.parameters
            Text(
              "当前参数: a=\(params.x, specifier: "%.2f")  b=\(params.y, specifier: "%.2f")  c=\(params.z, specifier: "%.2f")"
            )
            .font(.system(.caption, design: .monospaced))
            .foregroundStyle(.secondary)

            Text("搜索摘要: \(model.simoneOrbit3DPreset.metricsSummary)")
              .font(.system(.caption, design: .monospaced))
              .foregroundStyle(.secondary)
              .fixedSize(horizontal: false, vertical: true)
          }
          .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
      }

      if model.selectedPattern == .gyirongDebrisFlow {
        VStack(alignment: .leading, spacing: 6) {
          Text("2026-08-26 吉隆—热索瓦河谷初步重建")
            .font(.headline)
          Text(
            "1:1 米制地形与建筑；源点 28.281051°N, 85.545404°E；7 m 为早期监测值。中央推算情景为峰值 15,000 m³/s、总量 1,730 万 m³，并非官方测量。"
          )
          .font(.caption)
          .foregroundStyle(.secondary)
          Text(
            "初始视点位于口岸上空。重置会恢复视点并从雪崩重放，浪头约 68 秒后抵达口岸。按 □ 切换河谷巡航：基础 250×；L1 或 R1 单键为 4,000×；同时按住为 64,000×。场景尺寸始终保持 1:1。"
          )
          .font(.caption)
          .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
      }

      if model.selectedPattern == .worldMap {
        VStack(alignment: .leading, spacing: 6) {
          Text("卫星地形漫游")
            .font(.headline)
          Text(
            "以吉隆口岸 28.281051°N, 85.545404°E 为起点，用四叉树按距离与高度动态细分，近处高分辨率、远处粗粒度地加载真实地形与卫星影像（z8–z15），中心瓦片叠加更细一级卫星图，边缘裙边消除接缝，相机自动跟随地形保持离地高度。地形来自 AWS Terrain Tiles（Mapzen Terrarium，开放数据）；卫星影像来自 Google Maps Map Tiles API，仅内存显示、不落盘。"
          )
          .font(.caption)
          .foregroundStyle(.secondary)
          Text(
            "按 □ 切换漫游模式：左摇杆转向/前后，右摇杆平移/升降（决定离地高度），L1 或 R1 加速，同时按住更快。地图数据 ©Google，地形 ©OpenStreetMap 贡献者 / Mapzen。"
          )
          .font(.caption)
          .foregroundStyle(.secondary)
          Text("地图数据 ©Google · 地形 AWS Terrain Tiles")
            .font(.caption2)
            .foregroundStyle(.secondary)

          HStack(alignment: .bottom, spacing: 18) {
            VStack(alignment: .leading, spacing: 6) {
              Text("飞行档位")
                .font(.caption)
                .foregroundStyle(.secondary)
              Picker("飞行档位", selection: $model.mapFlightTier) {
                ForEach(MapFlightTier.allCases) { tier in
                  Text(tier.displayName).tag(tier)
                }
              }
              .labelsHidden()
              .pickerStyle(.menu)
              .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            VStack(alignment: .leading, spacing: 6) {
              Text("中心清晰度")
                .font(.caption)
                .foregroundStyle(.secondary)
              Picker("中心清晰度", selection: $model.mapDetailLevel) {
                ForEach(MapDetailLevel.allCases) { level in
                  Text(level.displayName).tag(level)
                }
              }
              .labelsHidden()
              .pickerStyle(.segmented)
              .frame(maxWidth: .infinity)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            VStack(alignment: .leading, spacing: 6) {
              Text("影像来源")
                .font(.caption)
                .foregroundStyle(.secondary)
              Picker("影像来源", selection: $model.mapImagerySource) {
                ForEach(MapImagerySource.allCases) { source in
                  Text(source.displayName).tag(source)
                }
              }
              .labelsHidden()
              .pickerStyle(.segmented)
              .frame(maxWidth: .infinity)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
          }
          .frame(maxWidth: .infinity)

          Menu {
            Section("江浙沪") {
              ForEach(ChinaMountainDestination.jiangzhehu) { destination in
                Button(destination.displayName) {
                  model.relocateToCoordinate(destination.coordinate)
                  gameManager.resetNavigation()
                }
              }
            }
            Section("其他名山") {
              ForEach(ChinaMountainDestination.otherMountains) { destination in
                Button(destination.displayName) {
                  model.relocateToCoordinate(destination.coordinate)
                  gameManager.resetNavigation()
                }
              }
            }
          } label: {
            Label("跳转到中国名山", systemImage: "mountain.2.fill")
          }
          .menuStyle(.button)
          .buttonStyle(.borderedProminent)

          Text("状态: \(model.mapStatus.isEmpty ? "等待地图…" : model.mapStatus)")
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .task {
          while !Task.isCancelled {
            model.refreshMapStatus()
            try? await Task.sleep(for: .milliseconds(300))
          }
        }
      }

      if model.selectedPattern == .starsea {
        VStack(alignment: .leading, spacing: 10) {
          Text("星海漫游（致敬《星布谷地》星海旅行）")
            .font(.headline)
          Text(
            "乘坐雕花木船航行于漂浮着两万余颗多尺度立体圆润五角星的发光星海，前方为幻彩内湾巨型弯月驿站，四周环布禾夏 H83 区 12 座多阶梯星屿与海面精致漂浮小物。采用 5 层空间四叉树（16m×16m 地块）分级与 4× Memoryless MSAA 抗锯齿：近处地块全 3D 星群与水波高清锐利、带眨眼互动；远处地块平滑切换为柔焦星流光斑，兼顾无跳变视野与 90Hz 低延迟响应。"
          )
          .font(.caption)
          .foregroundStyle(.secondary)
          Text(
            "手柄操作与既有方式一致：左摇杆前进/后退与左右转向，右摇杆左右平移与海面附近上下微调视角（自动限制在船只与海面附近 0.90–4.15 m，防止原地飞升或潜入海底），L1/R1 加速航行。"
          )
          .font(.caption)
          .foregroundStyle(.secondary)

          HStack(spacing: 16) {
            Text("海域风格")
              .font(.caption)
              .foregroundStyle(.secondary)
            Picker("海域风格", selection: $model.starseaZoneTheme) {
              ForEach(StarseaZoneTheme.allCases) { theme in
                Text(theme.displayName).tag(theme)
              }
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            .frame(maxWidth: 360)
          }

          HStack(spacing: 10) {
            Text("窗口快捷控船:")
              .font(.caption)
              .foregroundStyle(.secondary)
            Button("前进") {
              gameManager.applyStarseaBoatStep(forward: 1, right: 0, up: 0, yaw: 0, distance: 4.5)
            }
            .buttonStyle(.bordered)
            Button("后退") {
              gameManager.applyStarseaBoatStep(forward: -1, right: 0, up: 0, yaw: 0, distance: 4.5)
            }
            .buttonStyle(.bordered)
            Button("左转") {
              gameManager.applyStarseaBoatStep(forward: 0, right: 0, up: 0, yaw: 0.28, distance: 0)
            }
            .buttonStyle(.bordered)
            Button("右转") {
              gameManager.applyStarseaBoatStep(forward: 0, right: 0, up: 0, yaw: -0.28, distance: 0)
            }
            .buttonStyle(.bordered)
            Button("微升") {
              gameManager.applyStarseaBoatStep(forward: 0, right: 0, up: 1, yaw: 0, distance: 0.45)
            }
            .buttonStyle(.bordered)
            Button("微降") {
              gameManager.applyStarseaBoatStep(forward: 0, right: 0, up: -1, yaw: 0, distance: 0.45)
            }
            .buttonStyle(.bordered)
          }

          Text("航行状态: \(model.starseaStatus.isEmpty ? "准备起航…" : model.starseaStatus)")
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .task {
          while !Task.isCancelled {
            model.refreshStarseaStatus()
            try? await Task.sleep(for: .milliseconds(300))
          }
        }
      }

      if model.selectedPattern == .dynamicBox {
        VStack(alignment: .leading, spacing: 8) {
          Text("动态着色器加载")
            .font(.headline)

          HStack(spacing: 10) {
            Picker("着色器", selection: $model.dynamicBoxSelectedShader) {
              ForEach(model.dynamicBoxAvailableShaders, id: \.self) { name in
                Text(name).tag(name)
              }
            }
            .pickerStyle(.menu)
            .frame(width: 288)

            Button(action: { model.nextDynamicBoxShader() }) {
              Image(systemName: "arrow.right.circle.fill")
                .font(.title3)
            }
            .buttonStyle(.borderless)
            .accessibilityLabel("下一个着色器")
            .help("切换到下一个着色器")
            .frame(width: 60, height: 36)
            .padding(.horizontal, 6)
            .contentShape(Rectangle())
            .disabled(model.dynamicBoxAvailableShaders.count <= 1)

            Button(action: { model.refreshShaderList() }) {
              Image(systemName: "arrow.clockwise")
            }
            .buttonStyle(.borderless)
            .accessibilityLabel("刷新着色器列表")
          }

          Text("状态: \(model.dynamicBoxStatus)")
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .task {
          model.activateDynamicBoxShaderPanel()
          var refreshCount = 1
          while !Task.isCancelled {
            model.refreshDynamicBoxStatus()
            if refreshCount % 25 == 0 { model.refreshShaderList() }
            refreshCount += 1
            try? await Task.sleep(for: .milliseconds(200))
          }
        }
      }

      if model.selectedPattern.supportsOriginCellInspection {
        Toggle(isOn: $model.originCellInspectionEnabled) {
          VStack(alignment: .leading, spacing: 2) {
            Text("原点胞高亮")
            Text("自动暂停并加粗高亮包含原点的一个胞")
              .font(.caption)
              .foregroundStyle(.secondary)
          }
        }
        .toggleStyle(.switch)
        .padding(.top, 2)
      }
    }
    .frame(maxWidth: .infinity, alignment: .center)
  }
}

#Preview(windowStyle: .automatic) {
  ContentView()
    .environment(AppModel())
}
