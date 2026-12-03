from __future__ import annotations

from typing import Union
from utilspy.transFromQuat import transFromQuat
import numpy as np


def _rotate_vector_batch(qs, v=np.array([1.0, 0.0, 0.0])):
	"""Rotate vector v by each quaternion (qs shape (4,) or (4,N))."""
	qs = np.asarray(qs, dtype=float)
	v = np.asarray(v, dtype=float).flatten()
	if qs.ndim == 1:
		qs = qs.reshape(4, 1)
	# normalize
	norms = np.linalg.norm(qs, axis=0, keepdims=True)
	norms[norms == 0] = 1.0
	qs = qs / norms
	w = qs[0]; x = qs[1]; y = qs[2]; z = qs[3]
	
	# v' = v + 2 * r x (r x v + w * v)
	vx, vy, vz = v[0], v[1], v[2]
	
	# r x v
	rxv_x = y*vz - z*vy
	rxv_y = z*vx - x*vz
	rxv_z = x*vy - y*vx
	
	# term = r x v + w * v
	term_x = rxv_x + w*vx
	term_y = rxv_y + w*vy
	term_z = rxv_z + w*vz
	
	# r x term
	rxterm_x = y*term_z - z*term_y
	rxterm_y = z*term_x - x*term_z
	rxterm_z = x*term_y - y*term_x
	
	out_x = vx + 2*rxterm_x
	out_y = vy + 2*rxterm_y
	out_z = vz + 2*rxterm_z
	
	out = np.vstack((out_x, out_y, out_z))
	return out if out.shape[1] > 1 else out[:, 0]




def myMeasurementLikelihoodFcn(
	x_pred,
	y,
	fx,
	fy,
	T_ce,
	n_samples=10000,
	sigma=15.0,
	bin_width=0.05,
)-> Union[np.ndarray, float]:
	"""Compare observed and predicted signed 2D segment directions.

	``sigma`` is the expected keypoint noise in pixels. It is converted to an
	angular uncertainty using the observed segment length.
	"""

	y = np.asarray(y, dtype=float).reshape(-1)

	pt0 = y[0:2]
	pt1 = y[3:5]
	d = pt1 - pt0
	segment_length = np.linalg.norm(d)
	if not np.isfinite(segment_length) or segment_length < 1e-12:
		q = np.asarray(x_pred)
		return 0.0 if q.ndim == 1 else np.zeros(q.shape[1], dtype=float)
	observed_dir = d / segment_length

	q = np.asarray(x_pred, dtype=float)

	# Match the negative-X sensor-to-segment convention used in main1.py.
	l_w = _rotate_vector_batch(q, np.array([-1.0, 0.0, 0.0]))

	# camera frame
	T_ce = np.asarray(T_ce, dtype=float)
	if T_ce.shape != (3, 3):
		raise ValueError("T_ce must be a 3x3 matrix.")
	l_c = T_ce @ l_w  # (3,) or (3,N)

	# Project the 3D segment direction onto the image plane. Keeping both
	# components preserves the sign, unlike the old du/dv slope comparison.
	predicted_2d = np.vstack((fx * l_c[0], fy * l_c[1]))
	if predicted_2d.ndim == 1:
		predicted_2d = predicted_2d.reshape(2, 1)
	predicted_norm = np.linalg.norm(predicted_2d, axis=0)
	valid = predicted_norm > 1e-12
	predicted_dir = np.zeros_like(predicted_2d)
	predicted_dir[:, valid] = predicted_2d[:, valid] / predicted_norm[valid]

	cos_angle = np.clip(observed_dir @ predicted_dir, -1.0, 1.0)
	angle_error = np.arccos(cos_angle)
	angular_sigma = max(np.arctan2(float(sigma), segment_length), np.deg2rad(1.0))
	likelihood = np.exp(-0.5 * (angle_error / angular_sigma) ** 2)
	likelihood[~valid] = 0.0
	likelihood = np.maximum(likelihood, 1e-300)

	return float(likelihood[0]) if q.ndim == 1 else likelihood


if __name__ == "__main__":
	# Minimal self-test to ensure the function executes
	# Dummy inputs
	# q = np.array([1.0, 0.0, 0.0, 0.0])  # single quaternion
	# qs = np.array([[1.0, 0.0, 0.0],  # w row after reshape later -> use shape (4,N)
	# 			   [0.0, 0.0, 0.0],
	# 			   [0.0, 0.1, 0.2],
	# 			   [0.0, 0.0, 0.0]])  # batch (w,x,y,z) columns
	# y = np.array([100.0, 200.0, 0.9, 120.0, 230.0])
	# fx, fy = 1000.0, 1000.0
	# T = np.eye(3)

	# val_single = myMeasurementLikelihoodFcn(q, y, fx, fy, T)
	# val_batch = myMeasurementLikelihoodFcn(qs, y, fx, fy, T)
	# print("single:", val_single)
	# print("batch:", val_batch)

	# q_rand = np.random.rand(4)
	# q_rand /= np.linalg.norm(q_rand)
	q = _rotate_vector_batch(np.array([1.0, 0.0, -1.0, 0.0]), np.array([1.0, 1.0, 1.0]))
	# print(q_rand)
	print("rotate single:", q)

