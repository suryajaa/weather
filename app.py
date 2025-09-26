import pandas as pd
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.express as px
import numpy as np

# --- 1. Load Data and Preparation ---
# NOTE: This file (pune.csv) must be in the same directory as app.py
try:
    data = pd.read_csv('pune.csv')
except FileNotFoundError:
    print("Error: 'pune.csv' not found. Please ensure the data file is in the same directory.")
    # Create a dummy DataFrame to prevent immediate crash if file is missing
    data = pd.DataFrame({
        'date_time': pd.to_datetime([]),
        'tempC': [], 'maxtempC': [], 'mintempC': [],
        'humidity': [], 'precipMM': [], 'sunHour': [],
        'sunrise': [], 'sunset': [], 'DewPointC': [], 'HeatIndexC': [], 'WindGustKmph': [],
        'cloudcover': [], 'pressure': [], 'visibility': []
    })

# --- START OF USER'S DATA PREPROCESSING STEPS (SYNCED WITH LOCAL SCRIPT) ---

# 1. Define required columns and drop unnecessary ones
REQUIRED_COLUMNS = [
    'date_time', 'maxtempC', 'mintempC', 'sunHour', 'uvIndex','sunrise', 'sunset',
    'DewPointC', 'HeatIndexC', 'WindGustKmph',
    'cloudcover', 'humidity', 'precipMM', 'pressure', 'tempC', 'visibility',
]
# Create the final DataFrame `df` by only selecting columns present in both the raw data and the required list
df = data.filter(items=REQUIRED_COLUMNS)

# 2. Convert date_time to datetime
df['date_time'] = pd.to_datetime(df['date_time'])

# 3. Clean up 'sunrise' and 'sunset' and calculate 'day_length'
if not df.empty and 'sunrise' in df.columns and 'sunset' in df.columns:
    # Clean up time strings (removing AM/PM and stripping)
    df['sunrise'] = df['sunrise'].astype(str).str.replace('AM', '', regex=False).str.strip()
    df['sunset'] = df['sunset'].astype(str).str.replace('PM', '', regex=False).str.strip()

    # Convert to datetime objects, handling potential errors
    # Note: We use a dummy date (1900-01-01) for time-only conversions
    df['sunrise_time'] = pd.to_datetime(df['sunrise'], format='%H:%M', errors='coerce')
    df['sunset_time'] = pd.to_datetime(df['sunset'], format='%H:%M', errors='coerce')

    # Calculate day_length in hours (total_seconds / 3600)
    # The calculation handles sunset being later than sunrise correctly, even with dummy dates
    df['day_length'] = (df['sunset_time'] - df['sunrise_time']).dt.total_seconds() / 3600
    
    # Drop the intermediate time columns
    df = df.drop(columns=['sunrise_time', 'sunset_time'], errors='ignore')
    
# 4. Extract 'year' (re-extracted here for consistency with your script, although done above)
df['year'] = df['date_time'].dt.year

# --- END OF USER'S DATA PREPROCESSING STEPS ---

# Determine min/max year from the dataset for dynamic slider bounds
MIN_YEAR = df['year'].min() if not df.empty else 2008
MAX_YEAR = df['year'].max() if not df.empty else 2022

# Initialize Dash app
app = dash.Dash(__name__)
app.title = "Pune Weather Dashboard"

# Define a color palette and styles for better UI
COLORS = {
    'background': '#F4F7F9',  # Light background for the page
    'text': '#2C3E50',        # Dark text for readability
    'primary': '#3498DB',     # Blue for accents (e.g., Average/Line Color)
    'secondary': '#E74C3C',   # Red for lows/Min
    'tertiary': '#27AE60'     # Green for highs/Max
}

CONTROL_PANEL_STYLE = {
    'width': '28%',
    'display': 'inline-block',
    'verticalAlign': 'top',
    'padding': '20px',
    'boxShadow': '0 4px 12px 0 rgba(0,0,0,0.08)', # Enhanced shadow
    'borderRadius': '12px',
    'backgroundColor': 'white',
    'marginRight': '2%'
}

CHART_PANEL_STYLE = {
    'width': '70%',
    'display': 'inline-block',
    'padding': '20px',
    'boxShadow': '0 4px 12px 0 rgba(0,0,0,0.08)',
    'borderRadius': '12px',
    'backgroundColor': 'white',
    # FIX: Set a minimum height for the chart container to prevent infinite rendering issues
    'minHeight': '650px', 
}

SUMMARY_CARD_BASE_STYLE = {
    'padding': '15px 25px',
    'borderRadius': '8px',
    'margin': '5px 10px 5px 0',
    'textAlign': 'left',
    'minWidth': '180px',
    'flexGrow': 1,
    'boxShadow': '0 2px 4px 0 rgba(0,0,0,0.05)',
    'transition': 'transform 0.2s', # Add subtle hover effect
    'cursor': 'default',
}

# --- Helper function for safe statistic formatting ---
def safe_format(value, unit=""):
    """Checks for NaN/None and formats the value with 2 decimal places, or returns 'N/A'."""
    # pd.isna handles both np.nan and None
    if pd.isna(value) or value is None:
        return "N/A"
    return f"{value:.2f} {unit}"


# --- 2. Layout (The Interactive Controls) ---
app.layout = html.Div(style={'fontFamily': 'Inter, sans-serif', 'maxWidth': '1600px', 'margin': 'auto', 'backgroundColor': COLORS['background'], 'minHeight': '100vh', 'padding': '20px'}, children=[

    html.H1("Pune Historical Weather Analysis", style={
        'textAlign': 'center',
        'color': COLORS['text'],
        'padding': '20px',
        'borderBottom': f'3px solid {COLORS["primary"]}',
        'marginBottom': '30px',
        'fontWeight': 800
    }),

    html.Div([
        # Control Panel (Left Column)
        html.Div([

            # --- Year Range Selection ---
            html.Div([
                html.Label("1. Select Year Range (2008 to latest):", style={'fontWeight': 'bold', 'marginBottom': '10px', 'display': 'block', 'color': COLORS['text']}),
                dcc.RangeSlider(
                    id='year-slider',
                    min=MIN_YEAR,
                    max=MAX_YEAR,
                    value=[MAX_YEAR - 5, MAX_YEAR] if MAX_YEAR > MIN_YEAR else [MIN_YEAR, MAX_YEAR],
                    marks={y: {'label': str(y), 'style': {'color': COLORS['text']}} for y in range(MIN_YEAR, MAX_YEAR + 1, 2)},
                    step=1,
                    tooltip={"placement": "bottom", "always_visible": True},
                    className='custom-slider'
                ),
            ], style={'marginBottom': '30px', 'padding': '15px', 'border': '1px solid #ECF0F1', 'borderRadius': '8px', 'backgroundColor': '#fff'}),

            # --- Parameter Selection ---
            html.Div([
                html.Label("2. Select Weather Parameter:", style={'fontWeight': 'bold', 'marginBottom': '10px', 'display': 'block', 'color': COLORS['text']}),
                dcc.Dropdown(
                    id='parameter-dropdown',
                    options=[
                        {'label': 'Average Temperature (°C)', 'value': 'tempC'},
                        {'label': 'Maximum Temperature (°C)', 'value': 'maxtempC'},
                        {'label': 'Minimum Temperature (°C)', 'value': 'mintempC'},
                        {'label': 'Humidity (%)', 'value': 'humidity'},
                        {'label': 'Precipitation (mm)', 'value': 'precipMM'},
                        {'label': 'Sun Hours', 'value': 'sunHour'},
                        # ADDED: New feature calculated from the user's preprocessing steps
                        {'label': 'Day Length (Hours)', 'value': 'day_length'} 
                    ],
                    value='tempC',
                    clearable=False,
                    style={'borderRadius': '5px'}
                ),
            ], style={'marginBottom': '30px', 'padding': '15px', 'border': '1px solid #ECF0F1', 'borderRadius': '8px', 'backgroundColor': '#fff'}),

            # --- Timeline/Granularity Selection (Resampling) ---
            html.Div([
                html.Label("3. Select Trend Granularity:", style={'fontWeight': 'bold', 'marginBottom': '10px', 'display': 'block', 'color': COLORS['text']}),
                dcc.Dropdown(
                    id='timeline-dropdown',
                    options=[
                        {'label': 'Daily Trend (High Detail)', 'value': 'D'},
                        {'label': 'Weekly Trend', 'value': 'W'},
                        {'label': 'Monthly Trend', 'value': 'M'},
                        {'label': 'Quarterly Trend', 'value': 'Q'},
                        {'label': 'Yearly Trend (Low Detail)', 'value': 'Y'}
                    ],
                    value='W', # Default to Weekly trend
                    clearable=False,
                    style={'borderRadius': '5px'}
                ),
            ], style={'padding': '15px', 'border': '1px solid #ECF0F1', 'borderRadius': '8px', 'backgroundColor': '#fff'}),

        ], style=CONTROL_PANEL_STYLE),


        # Chart and Summary Panel (Right Column)
        html.Div([
            # FIX: Enforce a fixed height on the chart container element
            dcc.Graph(id='weather-line-chart', config={'displayModeBar': False}, style={'height': '550px'}), 

            html.H3("Key Statistics for Selected Range:", style={'color': COLORS['text'], 'marginTop': '20px', 'fontWeight': 600}),
            html.Div(id='summary-stats', style={
                'display': 'flex',
                'flexWrap': 'wrap',
                'justifyContent': 'flex-start',
                'gap': '20px',
                'marginTop': '10px'
            })
        ], style=CHART_PANEL_STYLE)
    ], style={'display': 'flex', 'flexDirection': 'row', 'justifyContent': 'space-between', 'alignItems': 'stretch'}),
])


# --- 3. Callback (The Interactivity Logic) ---
@app.callback(
    [Output('weather-line-chart', 'figure'),
     Output('summary-stats', 'children')],
    [Input('year-slider', 'value'),
     Input('parameter-dropdown', 'value'),
     Input('timeline-dropdown', 'value')],
    # FIX: Prevent the callback from running when the app starts up, forcing user interaction.
    prevent_initial_call=True
)
def update_dashboard(year_range, parameter, resample_freq):
    # Ensure data is not empty before filtering and resampling
    if df.empty:
        return {}, [html.Div("No data loaded. Check 'pune.csv' file path.", style={'color': COLORS['secondary']})]

    # 1. Filter data based on the Year Slider input
    filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

    # Check if any data remains after filtering
    if filtered_df.empty:
        return {}, [html.Div(f"No data available for the selected range: {year_range[0]} to {year_range[1]}", style={'color': COLORS['secondary']})]

    # Prepare for resampling by setting 'date_time' as index
    filtered_df = filtered_df.set_index('date_time')

    # 2. Resample the data based on the Timeline/Granularity Dropdown input
    # Use sum for precipitation (total over time period), mean for all others
    if parameter == 'precipMM':
        resampled = filtered_df[parameter].resample(resample_freq).sum()
    else:
        # Note: 'day_length' is already a calculated average, so mean() is appropriate for aggregation
        resampled = filtered_df[parameter].resample(resample_freq).mean()
        
    # Drop NaNs from the resampled series to ensure clean statistics
    resampled = resampled.dropna()

    # Check if data remains after resampling and dropping NaNs
    if resampled.empty:
        return {}, [html.Div(f"No valid data found after resampling in the selected range.", style={'color': COLORS['secondary']})]

    # Convert the clean series to a DataFrame for Plotly
    resampled_df = resampled.reset_index()

    # Get the display label for the selected parameter
    param_options = [
        {'label': 'Average Temperature (°C)', 'value': 'tempC'},
        {'label': 'Maximum Temperature (°C)', 'value': 'maxtempC'},
        {'label': 'Minimum Temperature (°C)', 'value': 'mintempC'},
        {'label': 'Humidity (%)', 'value': 'humidity'},
        {'label': 'Precipitation (mm)', 'value': 'precipMM'},
        {'label': 'Sun Hours', 'value': 'sunHour'},
        {'label': 'Day Length (Hours)', 'value': 'day_length'}
    ]
    param_label = next((opt['label'] for opt in param_options if opt['value'] == parameter), parameter)

    # Get the display label for the selected frequency
    freq_options = [
        {'label': 'Daily Trend (High Detail)', 'value': 'D'},
        {'label': 'Weekly Trend', 'value': 'W'},
        {'label': 'Monthly Trend', 'value': 'M'},
        {'label': 'Quarterly Trend', 'value': 'Q'},
        {'label': 'Yearly Trend (Low Detail)', 'value': 'Y'}
    ]
    freq_label = next((opt['label'] for opt in freq_options if opt['value'] == resample_freq), resample_freq)

    # 3. Plotly line chart
    # NOTE: 'line_color' is intentionally omitted here to fix the TypeError.
    fig = px.line(resampled_df, 
                  x='date_time', 
                  y=parameter,
                  title=f'{param_label} Trend ({freq_label})',
                  labels={'date_time': 'Date', parameter: param_label},
                  template='plotly_white')
    
    # Set the height for the figure layout
    fig.update_layout(height=550) 
    
    # FIX: Use update_traces() to set the line color (This is the correct way)
    fig.update_traces(line_color=COLORS['primary'])

    # FIX: Explicitly set the x-axis to auto-range to prevent infinite zooming/scaling issues.
    fig.update_xaxes(type='date', autorange=True, fixedrange=False) 
    
    fig.update_layout(
        margin={"t": 70, "b": 50, "l": 50, "r": 50},
        title_font_size=20,
        title_font_color=COLORS['text']
    )


    # 4. Summary stats
    stats_children = [
        # MAX Card (Green/Tertiary)
        html.Div([
            html.P("Maximum:", style={'margin': '0', 'fontSize': '14px', 'color': COLORS['text'], 'fontWeight': 500}),
            # FIX: Use safe_format
            html.H4(safe_format(resampled.max()), style={'margin': '5px 0 0 0', 'color': COLORS['tertiary'], 'fontSize': '24px'})
        ], style={**SUMMARY_CARD_BASE_STYLE, 'borderLeft': f'5px solid {COLORS["tertiary"]}', 'backgroundColor': '#E8F6F3'}),

        # MIN Card (Red/Secondary)
        html.Div([
            html.P("Minimum:", style={'margin': '0', 'fontSize': '14px', 'color': COLORS['text'], 'fontWeight': 500}),
            # FIX: Use safe_format
            html.H4(safe_format(resampled.min()), style={'margin': '5px 0 0 0', 'color': COLORS['secondary'], 'fontSize': '24px'})
        ], style={**SUMMARY_CARD_BASE_STYLE, 'borderLeft': f'5px solid {COLORS["secondary"]}', 'backgroundColor': '#FADBD8'}),

        # AVERAGE Card (Blue/Primary)
        html.Div([
            html.P("Average:", style={'margin': '0', 'fontSize': '14px', 'color': COLORS['text'], 'fontWeight': 500}),
            # FIX: Use safe_format
            html.H4(safe_format(resampled.mean()), style={'margin': '5px 0 0 0', 'color': COLORS['primary'], 'fontSize': '24px'})
        ], style={**SUMMARY_CARD_BASE_STYLE, 'borderLeft': f'5px solid {COLORS["primary"]}', 'backgroundColor': '#D6EAF8'}),
    ]

    # Add Total for Precipitation (Purple)
    if parameter == 'precipMM':
        stats_children.append(
            html.Div([
                html.P("Total Rainfall:", style={'margin': '0', 'fontSize': '14px', 'color': COLORS['text'], 'fontWeight': 500}),
                # FIX: Use safe_format with unit
                html.H4(safe_format(resampled.sum(), "mm"), style={'margin': '5px 0 0 0', 'color': '#8E44AD', 'fontSize': '24px'})
            ], style={**SUMMARY_CARD_BASE_STYLE, 'borderLeft': '5px solid #8E44AD', 'backgroundColor': '#EBDEF0'})
        )

    return fig, stats_children

# Run app
if __name__ == '__main__':
    # You must run this file from your local terminal: python app.py
    # Then access the link printed in the terminal (usually http://127.0.0.1:8050/)
    app.run(debug=True)
