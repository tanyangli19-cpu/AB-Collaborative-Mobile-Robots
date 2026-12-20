"""Read the same W geometry and block containment rule as robot A."""
import cv2
from control.push_planner import w_zone, box_inside_circle, CIRCLE_MARGIN_PX

def draw_w(frame, zone):
    x,y,r=zone
    center=(round(x),round(y))
    cv2.circle(frame,center,round(r),(80,200,80),2)
    cv2.circle(frame,center,round(r-CIRCLE_MARGIN_PX),(0,220,255),1)
    cv2.drawMarker(frame,center,(80,200,80),cv2.MARKER_CROSS,14,2)
    cv2.putText(frame,f'W AB HANDOFF | ({x:.0f},{y:.0f}) R={r:.0f} SAFE={r-CIRCLE_MARGIN_PX:.0f}',(max(5,round(x-r)),max(130,round(y-r-10))),cv2.FONT_HERSHEY_SIMPLEX,.5,(80,200,80),2)

def inside_w(group, zone):
    return group.get('box') is not None and box_inside_circle(group['box'],zone)
