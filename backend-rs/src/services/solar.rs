use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, NaiveTime, Utc, Weekday};

/// Exact local sunrise & sunset times (America/Chicago CST/CDT) computed via the
/// NOAA astronomical solar position algorithm (accurate to ~1 minute, zero API calls).
#[derive(Debug, Clone)]
pub struct SolarTimes {
    /// Human-readable 12-hour clock label, e.g., `"7:13 AM"`
    pub sunrise_label: String,
    /// Human-readable 12-hour clock label, e.g., `"5:01 PM"`
    pub sunset_label: String,
    /// Local hour (0..=23) containing sunrise, for matching hourly forecast cards
    pub sunrise_hour: u32,
    /// Local hour (0..=23) containing sunset, for matching hourly forecast cards
    pub sunset_hour: u32,
}

fn dst_bounds_utc(year: i32) -> (DateTime<Utc>, DateTime<Utc>) {
    let march_1 = NaiveDate::from_ymd_opt(year, 3, 1).unwrap();
    let days_to_first_sun_mar = (7 + Weekday::Sun.num_days_from_monday() as i32
        - march_1.weekday().num_days_from_monday() as i32)
        % 7;
    // 2:00 AM CST = 08:00 UTC on 2nd Sunday in March
    let start_date = NaiveDate::from_ymd_opt(year, 3, 1 + days_to_first_sun_mar as u32 + 7).unwrap();
    let start_utc = DateTime::<Utc>::from_naive_utc_and_offset(
        NaiveDateTime::new(start_date, NaiveTime::from_hms_opt(8, 0, 0).unwrap()),
        Utc,
    );

    let nov_1 = NaiveDate::from_ymd_opt(year, 11, 1).unwrap();
    let days_to_first_sun_nov = (7 + Weekday::Sun.num_days_from_monday() as i32
        - nov_1.weekday().num_days_from_monday() as i32)
        % 7;
    // 2:00 AM CDT = 07:00 UTC on 1st Sunday in November
    let end_date = NaiveDate::from_ymd_opt(year, 11, 1 + days_to_first_sun_nov as u32).unwrap();
    let end_utc = DateTime::<Utc>::from_naive_utc_and_offset(
        NaiveDateTime::new(end_date, NaiveTime::from_hms_opt(7, 0, 0).unwrap()),
        Utc,
    );
    (start_utc, end_utc)
}

/// Exact US Central Time UTC offset evaluated at an exact UTC instant (no 7–8h Saturday-night drift).
pub fn us_central_offset_hours_utc(now_utc: DateTime<Utc>) -> i32 {
    let (start_utc, end_utc) = dst_bounds_utc(now_utc.year());
    if now_utc >= start_utc && now_utc < end_utc {
        -5
    } else {
        -6
    }
}

/// Exact US Central Time UTC offset for a calendar date (used for noon/sunrise calculations).
pub fn us_central_offset_hours(date: NaiveDate) -> i32 {
    let noon_utc = DateTime::<Utc>::from_naive_utc_and_offset(
        NaiveDateTime::new(date, NaiveTime::from_hms_opt(18, 0, 0).unwrap()),
        Utc,
    );
    us_central_offset_hours_utc(noon_utc)
}

/// Computes local Central Time sunrise and sunset for `(lat, lon, date_str "YYYY-MM-DD")`.
pub fn sunrise_sunset_for_str(lat: f64, lon: f64, date_str: &str) -> Option<SolarTimes> {
    let date = NaiveDate::parse_from_str(date_str.get(0..10)?, "%Y-%m-%d").ok()?;
    sunrise_sunset_for_date(lat, lon, date)
}

/// Standard NOAA solar equations (zenith = 90.833° for atmospheric refraction + solar disc radius).
pub fn sunrise_sunset_for_date(lat: f64, lon: f64, date: NaiveDate) -> Option<SolarTimes> {
    let tz_hours = us_central_offset_hours(date) as f64;
    let doy = date.ordinal() as f64;
    let year_days = if is_leap_year(date.year()) { 366.0 } else { 365.0 };

    // Fractional year gamma (radians) evaluated at local solar noon
    let gamma = 2.0 * std::f64::consts::PI / year_days * (doy - 1.0);

    // Equation of time (minutes)
    let eqtime = 229.18
        * (0.000075
            + 0.001868 * gamma.cos()
            - 0.032077 * gamma.sin()
            - 0.014615 * (2.0 * gamma).cos()
            - 0.040849 * (2.0 * gamma).sin());

    // Solar declination angle (radians)
    let decl = 0.006918
        - 0.399912 * gamma.cos()
        + 0.070257 * gamma.sin()
        - 0.006758 * (2.0 * gamma).cos()
        + 0.000907 * (2.0 * gamma).sin()
        - 0.002697 * (3.0 * gamma).cos()
        + 0.00148 * (3.0 * gamma).sin();

    let lat_rad = lat.to_radians();
    let zenith_rad = 90.833_f64.to_radians();
    let cos_ha = (zenith_rad.cos() / (lat_rad.cos() * decl.cos())) - (lat_rad.tan() * decl.tan());
    if !(-1.0..=1.0).contains(&cos_ha) {
        return None;
    }
    let ha_deg = cos_ha.acos().to_degrees();

    // Local solar noon in minutes from local midnight
    let solar_noon_min = 720.0 - 4.0 * lon - eqtime + tz_hours * 60.0;
    let sunrise_min = (solar_noon_min - ha_deg * 4.0).round() as i32;
    let sunset_min = (solar_noon_min + ha_deg * 4.0).round() as i32;

    let (sr_h, sr_label) = format_minutes_12h(sunrise_min);
    let (ss_h, ss_label) = format_minutes_12h(sunset_min);

    Some(SolarTimes {
        sunrise_label: sr_label,
        sunset_label: ss_label,
        sunrise_hour: sr_h,
        sunset_hour: ss_h,
    })
}

/// Computes exact solar elevation angle (degrees above horizon; `< 0°` = night, `> 8°` = active daytime
/// solar radiative heating) via NOAA solar geometry equations (zero API calls).
pub fn solar_elevation_deg_utc(lat: f64, lon: f64, dt_utc: DateTime<Utc>) -> f64 {
    use chrono::Timelike;
    let doy = dt_utc.ordinal() as f64;
    let year_days = if is_leap_year(dt_utc.year()) { 366.0 } else { 365.0 };
    let utc_hrs = dt_utc.hour() as f64 + dt_utc.minute() as f64 / 60.0 + dt_utc.second() as f64 / 3600.0;
    let gamma = 2.0 * std::f64::consts::PI / year_days * (doy - 1.0 + (utc_hrs - 12.0) / 24.0);
    let eqtime = 229.18
        * (0.000075
            + 0.001868 * gamma.cos()
            - 0.032077 * gamma.sin()
            - 0.014615 * (2.0 * gamma).cos()
            - 0.040849 * (2.0 * gamma).sin());
    let decl = 0.006918
        - 0.399912 * gamma.cos()
        + 0.070257 * gamma.sin()
        - 0.006758 * (2.0 * gamma).cos()
        + 0.000907 * (2.0 * gamma).sin()
        - 0.002697 * (3.0 * gamma).cos()
        + 0.00148 * (3.0 * gamma).sin();
    let tst_min = (utc_hrs * 60.0 + eqtime + 4.0 * lon).rem_euclid(1440.0);
    let ha_rad = ((tst_min / 4.0) - 180.0).to_radians();
    let lat_rad = lat.to_radians();
    let sin_elev = (lat_rad.sin() * decl.sin() + lat_rad.cos() * decl.cos() * ha_rad.cos()).clamp(-1.0, 1.0);
    sin_elev.asin().to_degrees()
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn format_minutes_12h(total_min: i32) -> (u32, String) {
    let wrapped = total_min.rem_euclid(1440) as u32;
    let h24 = wrapped / 60;
    let m = wrapped % 60;
    let (h12, ampm) = match h24 {
        0 => (12, "AM"),
        1..=11 => (h24, "AM"),
        12 => (12, "PM"),
        _ => (h24 - 12, "PM"),
    };
    (h24, format!("{}:{:02} {}", h12, m, ampm))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_accurate_arkansas_sunrise_and_sunset() {
        // Beebe / Central AR (35.0864°N, 91.9043°W) on Dec 14 (CST = -6):
        // Expected sunrise ~7:09 AM (hour 7), sunset ~4:59 PM (hour 16)
        let winter = sunrise_sunset_for_str(35.0864, -91.9043, "2026-12-14").unwrap();
        assert_eq!(winter.sunrise_hour, 7);
        assert_eq!(winter.sunset_hour, 16);
        assert!(winter.sunrise_label.starts_with("7:0"), "got {}", winter.sunrise_label);
        assert!(winter.sunset_label.starts_with("4:5"), "got {}", winter.sunset_label);

        // Summer solstice June 21 (CDT = -5):
        // Expected sunrise ~5:54 AM (hour 5), sunset ~8:26 PM (hour 20)
        let summer = sunrise_sunset_for_str(35.0864, -91.9043, "2026-06-21").unwrap();
        assert_eq!(summer.sunrise_hour, 5);
        assert_eq!(summer.sunset_hour, 20);
        assert!(summer.sunrise_label.starts_with("5:5"), "got {}", summer.sunrise_label);
        assert!(summer.sunset_label.starts_with("8:2"), "got {}", summer.sunset_label);
    }
}
