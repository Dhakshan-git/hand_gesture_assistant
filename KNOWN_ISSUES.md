# AETHER — Known Issues & Hardware-Dependent Limitations

## Verified Limitations

1. **Physical Webcam & Live Desktop Verification Pending**
   - Automated tests use synthetic anatomical 21-point landmark fixtures and `SimulationMouseController` so tests never move the real mouse.
   - Real-world gesture accuracy, false-positive rate, lighting robustness, and physical SendInput/Win32 window-manipulation feel must be validated manually with your laptop webcam and desktop applications.

2. **Monocular RGB Depth Ambiguity**
   - Standard laptop webcams lack depth sensors. While AETHER blends 2D aspect-corrected distances with MediaPipe's estimated 3D world landmarks for pinch detection, extreme edge-on hand angles or overlapping fingers can still degrade pinch reliability.

3. **Elevated (Administrator) Windows & UAC Prompts (UIPI)**
   - By design, AETHER runs as a standard user without administrator privileges. Windows User Interface Privilege Isolation (UIPI) blocks non-elevated `SendInput` and `SetWindowPos` calls targeting elevated windows, Task Manager, UAC prompts, or secure desktops. AETHER does not attempt to bypass these protections.

4. **Application-Specific Zoom Behavior**
   - Windows does not offer a single universal pinch-to-zoom IPC API across all legacy and modern desktop apps. AETHER maps focused processes to `Ctrl+Wheel` or `Ctrl+Plus/Minus`, with optional Windows Magnifier (`Win+Plus/Minus`) fallback. Apps that ignore those shortcuts will not zoom natively.

5. **Fixed-Size & Frameless Custom Windows**
   - Some applications (dialogs, games, borderless fullscreen apps, custom-drawn tool windows) refuse `SetWindowPos` resizing or enforce minimum/maximum dimensions.

6. **Global Hotkey Registration**
   - If another program already reserves `Ctrl+Alt+Esc` or `Ctrl+Alt+P`, `pynput.keyboard.GlobalHotKeys` logs a warning and falls back to the in-app Dashboard and System Tray emergency stop controls. Hotkeys can be customized in `config/default.json`.

7. **Matplotlib Local Cache Notice in Restricted Environments**
   - `mediapipe` imports `matplotlib` internally; in sandboxed environments without write access to `%LOCALAPPDATA%\matplotlib`, Matplotlib prints a one-time notice and uses a temporary directory. On a normal Windows desktop this does not occur.

8. **OpenCV Version Note**
   - `mediapipe==1.5.0` installs `opencv-contrib-python` alongside `opencv-python`. If you package with PyInstaller or experience conflicting `cv2` DLLs, test the built executable on a clean environment or remove the redundant package inside the venv.

9. **PyInstaller Standalone Binary**
   - `aether.spec` and `scripts/build.ps1` are provided, but building and smoke-testing the frozen `.exe` on a clean Windows PC has not been executed in this session.
