import dash
from dash import dcc, html, callback, Input, Output, State, ctx
import numpy as np
import plotly.graph_objects as go
from numba import jit

# --- Optimized Core Calculation Function ---
@jit(nopython=True)
def calculate_pulse_fast(ff, Ampf, Phi, tt):
    """
    Fast pulse calculation using numba JIT compilation.
    """
    pul = np.zeros(len(tt))
    for i in range(len(ff)):
        for j in range(len(tt)):
            pul[j] += Ampf[i] * np.sin(2 * np.pi * ff[i] * tt[j] + Phi[i])
    return pul

def calculate_spectrum(phi2, phi3, emod, t0_fs, wavelength_center):
    """
    Optimized CHG spectral map calculation.
    """
    # --- Constants and Initial Parameters ---
    t0 = t0_fs * 1e-15
    c0 = 2.9979e8
    wl0 = 800e-9
    f0 = c0 / wl0
    w0 = 2 * np.pi * f0
    Emod_val = emod / 100.0
    sigmae = 0.0007

    # --- Frequency Domain Setup ---
    bwd = np.sqrt(2) * 0.441 / t0
    sigf = bwd / 2.355
    fi = f0 + 50e12
    fe = f0 - 50e12
    ff = np.linspace(fi, fe, 401)
    ww = 2 * np.pi * ff
    Ampf = np.exp(-(ff - f0)**2 / (2 * sigf**2))

    # --- Phase Calculation ---
    D2 = phi2 * 1e-30
    D3 = phi3 * 1e-45
    Phi = (1/2) * D2 * (ww - w0)**2 + D3 * (ww - w0)**3

    # --- Optimized Time Domain Pulse Calculation ---
    # Reduce time resolution for speed while maintaining accuracy
    dt = 0.005e-15  # 4x less resolution but still good
    tt = np.arange(-600e-15, 600e-15, dt)
    
    # Use fast JIT-compiled function
    pul = calculate_pulse_fast(ff, Ampf, Phi, tt)
    pul = pul / np.max(pul) if np.max(pul) != 0 else pul

    # --- Energy Modulation and Propagation ---
    zz0 = tt * c0
    dE = np.random.normal(0, sigmae, len(zz0))
    dE += pul * Emod_val

    # --- Optimized Spectral Map Calculation ---
    # Reduce r56 points for faster calculation
    r56_l = np.linspace(0, 130e-6, 65)  # Half the points for speed
    
    L = 8001  # Reduce histogram bins for speed
    spec_l = []

    # Pre-calculate frequency parameters
    T = (np.max(tt) - np.min(tt)) / L
    Fs = 1 / T
    dF = Fs / L
    freq = np.linspace(-Fs / 2, Fs / 2 - dF, L)
    
    # Calculate frequency range based on wavelength selection
    if wavelength_center == 400:
        f_min, f_max = 7.1379e14, 7.892e14
    elif wavelength_center == 266:
        f_min, f_max = 1.0e15, 1.2e15
    elif wavelength_center == 200:
        f_min, f_max = 1.35e15, 1.65e15
    else:  # Default to 400nm range
        f_min, f_max = 7.1379e14, 7.892e14
    
    f2i = int(np.floor((f_min - np.min(freq)) / dF))
    f2l = int(np.floor((f_max - np.min(freq)) / dF))
    
    # Ensure indices are valid
    f2i = max(0, min(f2i, L-1))
    f2l = max(f2i+10, min(f2l, L))  # Ensure minimum range

    # Pre-allocate arrays for speed
    dens_range = (np.min(zz0), np.max(zz0))
    
    for r56 in r56_l:
        zz = zz0 + dE * r56
        dens, _ = np.histogram(zz, bins=L, range=dens_range)
        spec = np.abs(np.fft.fftshift(np.fft.fft(dens)))**2
        spec_l.append(spec[f2i:f2l])

    spec_l = np.array(spec_l)
    
    # Create frequency axis for plotting
    freq_axis = np.linspace(f_min, f_max, spec_l.shape[1])
    wl_plot = (c0 / freq_axis) * 1e9

    return wl_plot, r56_l * 1e6, spec_l, tt * 1e15, pul

# --- Dash App Layout ---
app = dash.Dash(__name__)
server = app.server

app.layout = html.Div(style={'backgroundColor': '#f0f0f0', 'fontFamily': 'Arial, sans-serif', 'padding': '20px'}, children=[
    dcc.Store(id='params-store', data={
        'gdd': 0, 'tod': 0, 'pulselen': 45, 'emod': 0.6, 'wavelength': 400
    }),
    html.H1("Interactive CHG Spectral Map", style={'textAlign': 'center', 'color': '#333'}),
    html.Div(className='container', style={'display': 'flex', 'gap': '20px'}, children=[
        html.Div(className='controls', style={'width': '30%', 'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}, children=[
            html.H3("Parameters", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '10px'}),
            
            html.Label('Wavelength Center', style={'fontWeight': 'bold', 'marginTop': '10px'}),
            dcc.Dropdown(
                id='wavelength-dropdown',
                options=[
                    {'label': '400 nm', 'value': 400},
                    {'label': '266 nm', 'value': 266},
                    {'label': '200 nm', 'value': 200}
                ],
                value=400, 
                clearable=False, 
                style={'marginBottom': '20px'}
            ),
            
            html.Label('Group Delay Dispersion (GDD) [fs²]', style={'fontWeight': 'bold'}),
            dcc.Slider(id='gdd-slider', min=-5000, max=5000, step=100, value=0, marks=None, tooltip={"placement": "bottom", "always_visible": True}),
            dcc.Input(id='gdd-input', type='number', value=0, style={'width': '100%', 'marginTop': '5px', 'marginBottom': '20px'}),
            
            html.Label('Third-Order Dispersion (TOD) [fs³]', style={'fontWeight': 'bold'}),
            dcc.Slider(id='tod-slider', min=-50000, max=50000, step=1000, value=0, marks=None, tooltip={"placement": "bottom", "always_visible": True}),
            dcc.Input(id='tod-input', type='number', value=0, style={'width': '100%', 'marginTop': '5px', 'marginBottom': '20px'}),
            
            html.Label('Pulse Length [fs]', style={'fontWeight': 'bold'}),
            dcc.Slider(id='pulselen-slider', min=10, max=210, step=5, value=45, marks=None, tooltip={"placement": "bottom", "always_visible": True}),
            dcc.Input(id='pulselen-input', type='number', value=45, style={'width': '100%', 'marginTop': '5px', 'marginBottom': '20px'}),
            
            html.Label('Energy Modulation [%]', style={'fontWeight': 'bold'}),
            dcc.Slider(id='emod-slider', min=0, max=1, step=0.01, value=0.6, marks=None, tooltip={"placement": "bottom", "always_visible": True}),
            dcc.Input(id='emod-input', type='number', value=0.6, step=0.01, style={'width': '100%', 'marginTop': '5px'}),
            
            html.Div(style={'marginTop': '20px', 'padding': '10px', 'backgroundColor': '#f8f9fa', 'borderRadius': '4px'}, children=[
                html.Small("CHG spectra visualization", style={'color': '#6c757d'})
            ])
        ]),
        html.Div(className='plots', style={'width': '70%'}, children=[
            dcc.Graph(id='chg-spectral-map', style={'backgroundColor': 'white', 'padding': '10px', 'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)','height': '45vh'}),
            dcc.Graph(id='e-field-plot', style={'backgroundColor': 'white', 'padding': '10px', 'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)', 'marginTop': '20px', 'height': '45vh'}),
        ]),
    ]),
])

# --- Callbacks for Interactivity ---

@callback(
    Output('params-store', 'data'),
    Output('gdd-slider', 'value'), Output('gdd-input', 'value'),
    Output('tod-slider', 'value'), Output('tod-input', 'value'),
    Output('pulselen-slider', 'value'), Output('pulselen-input', 'value'),
    Output('emod-slider', 'value'), Output('emod-input', 'value'),
    Input('gdd-slider', 'value'), Input('gdd-input', 'value'),
    Input('tod-slider', 'value'), Input('tod-input', 'value'),
    Input('pulselen-slider', 'value'), Input('pulselen-input', 'value'),
    Input('emod-slider', 'value'), Input('emod-input', 'value'),
    Input('wavelength-dropdown', 'value'),
    State('params-store', 'data'),
    prevent_initial_call=True
)
def sync_controls_and_store(gdd_s, gdd_i, tod_s, tod_i, pls_s, pls_i, ems_s, ems_i, wl, data):
    triggered_id = ctx.triggered_id
    if triggered_id:
        if 'gdd' in triggered_id: data['gdd'] = gdd_s if triggered_id == 'gdd-slider' else gdd_i
        elif 'tod' in triggered_id: data['tod'] = tod_s if triggered_id == 'tod-slider' else tod_i
        elif 'pulselen' in triggered_id: data['pulselen'] = pls_s if triggered_id == 'pulselen-slider' else pls_i
        elif 'emod' in triggered_id: data['emod'] = ems_s if triggered_id == 'emod-slider' else ems_i
        elif 'wavelength' in triggered_id: data['wavelength'] = wl
    return (data, data['gdd'], data['gdd'], data['tod'], data['tod'],
            data['pulselen'], data['pulselen'], data['emod'], data['emod'])

@callback(
    Output('chg-spectral-map', 'figure'),
    Output('e-field-plot', 'figure'),
    Input('params-store', 'data')
)
def update_graphs_from_store(data):    
    wl_plot, r56, spec_data, tt, pul = calculate_spectrum(
        data['gdd'], data['tod'], data['emod'], data['pulselen'], data['wavelength']
    )
    
    fig_map = go.Figure(data=go.Heatmap(
        z=spec_data, x=wl_plot, y=r56,
        colorscale='Viridis',
        hovertemplate='Wavelength: %{x:.1f} nm<br>R₅₆: %{y:.1f} μm<br>Intensity: %{z:.2e}<extra></extra>'
    ))
    
    wavelength_ranges = {
        400: "400 nm Region",
        266: "266 nm Region", 
        200: "200 nm Region"
    }
    
    fig_map.update_layout(
        title=f'CHG Spectral Map - {wavelength_ranges.get(data["wavelength"], "Custom")}', 
        xaxis_title='Wavelength (nm)', 
        yaxis_title='R₅₆ (μm)', 
        margin=dict(l=40, r=40, b=40, t=40),
        xaxis=dict(autorange='reversed')
    )

    fig_efield = go.Figure(data=go.Scatter(x=tt, y=pul, mode='lines', line=dict(color='royalblue', width=1)))
    fig_efield.update_layout(
        title=f'E-field (Pulse Length: {data["pulselen"]} fs)', 
        xaxis_title='Time (fs)', 
        yaxis_title='Amplitude (a.u.)', 
        xaxis_range=[-600, 600], 
        yaxis_range=[-1.1, 1.1], 
        margin=dict(l=40, r=40, b=40, t=40)
    )

    return fig_map, fig_efield

if __name__ == '__main__':
    app.run(debug=True, port=8051)