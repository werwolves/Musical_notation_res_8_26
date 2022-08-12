
import sys
import time
import io
import logging
import json
import base64
import PIL.Image
import numpy as np



logging.basicConfig(stream=sys.stderr, level=logging.INFO)


def parseInputLine (line):
	if not ':' in line:
		buffer = base64.b64decode(line)
		return {'buffer': buffer}

	colon = line.index(':')
	protocol = line[:colon]
	body = line[colon + 1:]

	if protocol == 'base64':
		buffer = base64.b64decode(body)
		return {'buffer': buffer}
	elif protocol == 'json':
		return json.loads(body)
	elif protocol == 'echo':
		return {'_echo': body[:-1]}
	else:
		raise ValueError(f'unexpected input protocol: {protocol}')


def outputData (data):
	logging.info('output json: %d', len(data))
	print(data, end='\n')


def arrayFromImageBuffer (buffer):
	if type(buffer) is not bytes:
		logging.warn('[arrayFromImageBuffer]: input data is not bytes: %s', type(buffer))
		return None

	stream = io.BytesIO(buffer)
	image = PIL.Image.open(stream).convert('RGBA')
	image = np.array(image)

	# fill tranparent pixels with white
	alpha = image[:, :, 3]
	rgb = image[:, :, :3]
	rgb[alpha == 0] = 255

	return rgb


class StreamPredictor:
	def __init__(self):
		# the initialized signal
		print('', end='\r', flush = True)


	def session (self):
		logging.info('Waiting for request...')

		args = []
		kwarg = {}

		while True:
			data = sys.stdin.readline()
			logging.info('data read: %d', len(data))
			if not data or len(data) <= 1:
				break

			data = parseInputLine(data)
			if data.get('buffer'):
				if not len(args):
					args.append([])
				args[0].append(data['buffer'])
			else:
				kwarg = {**kwarg, **data}

		if kwarg.get('_echo'):
			print(kwarg['_echo'], end='\n\n', flush = True)
			logging.info(f'Echoed: "{kwarg["_echo"]}"')

			return True

		logging.info('Predicting...')
		t0 = time.time()
		count = 0
		predict_res = self.predict(*args, **kwarg)
		logging.info(f'=================================')
		logging.info(f'-=-=-=predict_res:{predict_res}')
		for result in predict_res:
			outputData(json.dumps(result))
			count += 1
		t1 = time.time()

		print('', end='\n', flush = True)
		logging.info(f'Prediction results ({count}) sent. ({t1 - t0:.3f}s)')

		return True


	# abstrct mehtod
	#def predict(*args, **kwarg):
