# Tone.py
import pygame
import numpy as np
import math

pygame.init()

bits = 16
sample_rate = 44100

pygame.mixer.pre_init(sample_rate, bits)

def sine_x(amp, freq, time_val):
    return int(round(amp * math.sin(2 * math.pi * freq * time_val)))

class Tone:
    # Atribut pentru a ține sunetul redat în prezent
    current_sound = None

    @staticmethod
    def sine(freq, duration=1, speaker=None):
        num_samples = int(round(sample_rate * duration))
        sound_buffer = np.zeros((num_samples, 2), dtype=np.int16)
        amplitude = 2 ** (bits - 1) - 1
        
        for sample_num in range(num_samples):
            time_val = float(sample_num / sample_rate)
            sine_val = sine_x(amplitude, freq, time_val)
            if speaker == 'r':
                sound_buffer[sample_num][1] = sine_val
            elif speaker == 'l':
                sound_buffer[sample_num][0] = sine_val
            else:
                sound_buffer[sample_num][0] = sine_val
                sound_buffer[sample_num][1] = sine_val

        sound = pygame.sndarray.make_sound(sound_buffer)
        # Oprește sunetul anterior dacă există
        if Tone.current_sound is not None:
            Tone.current_sound.stop()
        Tone.current_sound = sound
        sound.play(loops=0, maxtime=int(duration * 1000))
        # Nu blocăm execuția prin time.sleep()

    @staticmethod
    def stop():
        if Tone.current_sound is not None:
            Tone.current_sound.stop()
            Tone.current_sound = None
