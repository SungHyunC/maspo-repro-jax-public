"""Logical layout grid (everything is drawn at 1920x1080 and scaled to the window)."""
import pygame

W, H = 1920, 1080
SIDEBAR_W = 300
X0 = SIDEBAR_W + 64
X1 = W - 64
CW = X1 - X0
EYEBROW_Y = 40
TITLE_Y = 62
TAKE_Y = 120
SUB_Y = 158
CTRL_Y = 200
CHART_Y_CTRL = 262
CHART_Y = 212
FOOT_Y = 1032
CHART_BOTTOM = 1006

CONTENT = pygame.Rect(SIDEBAR_W, 0, W - SIDEBAR_W, H)
